#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "api/handlers.h"
#include "api/responses.h"
#include "api/responses_state.h"
#include "api/responses_stream.h"

#include "core/chat.h"
#include "core/markers.h"

#include "exec/backend.h"
#include "util/log.h"

#include "harness.h"

#ifdef ARCINT_LLAMA_VOCAB_GGUF
#include "llama.h"
#endif

// The stored output token ids of a Responses turn and the continuation built
// from them (docs/campaigns/feyntalk.md (on tag qfndev-history), the previous_response_id state and the
// token-mode concatenation). Red first: every case below is written against the
// store and the continuation path as they are — a stored turn keeps only the
// rendered prompt and the output items, so a continuation re-tokenises the
// whole rendered text and the model's own ids for the assistant turn are not
// reused. The transport half (`arcint.return_output_ids`, `output_ids_stored`,
// `output_ids`) is refused by name at the base.
//
// What is reached: parse_response_request, prepare_response (the continuation
// splice), run_response, stream_response, remember/ResponseStore, and the
// PreparedChat the route hands the backend (prompt_ids_text, prompt_tokens).
// Nothing here is a copy of product logic: the fixtures below are the model and
// the tokenizer, and take their ids and texts from their own tables.

namespace {

using namespace lgc;
using lgc::api::Context;
using lgc::api::PreparedResponse;
using lgc::api::ResponseRequest;
using lgc::api::SlotPool;
using json = nlohmann::json;

// ------------------------------------------------------------ the tokenizer
//
// Bytes as ids, with a table of recorded pieces matched longest-first in
// `encode`. `decoded` is the decode side for the ids the table's encode entries
// cannot name individually (a recorded word's sampled id, which is one id where
// the tokenizer makes several); a table id otherwise decodes to its own text.
class TableTokenizer final : public Tokenizer {
public:
    std::vector<std::pair<std::string, std::vector<int>>> table;
    std::vector<std::pair<int, std::string>>              decoded;

    std::vector<int> encode(std::string_view text) override {
        std::vector<int> out;
        size_t           i = 0;
        while (i < text.size()) {
            const std::vector<int>* best     = nullptr;
            size_t                  best_len = 0;
            for (const auto& [t, ids] : table) {
                if (t.size() <= best_len) continue;
                if (text.compare(i, t.size(), t) != 0) continue;
                best_len = t.size();
                best     = &ids;
            }
            if (best != nullptr && !best->empty()) {
                out.insert(out.end(), best->begin(), best->end());
                i += best_len;
            } else {
                out.push_back(static_cast<int>(static_cast<unsigned char>(text[i])));
                ++i;
            }
        }
        return out;
    }
    std::string decode(const std::vector<int>& ids) override {
        std::string out;
        for (int id : ids) out += decode_one(id);
        return out;
    }
    std::string decode_one(int id) override {
        for (const auto& [i, text] : decoded)
            if (i == id) return text;
        return std::string(1, static_cast<char>(static_cast<unsigned char>(id)));
    }
    int eos_id() const override { return 0; }
};

#ifdef ARCINT_LLAMA_VOCAB_GGUF
// The pinned tree's vocab-only GGUF, loaded with no device, and the two calls
// the product's llama tokenizer makes (encode without add_special, parsing
// special tokens; decode_one with the special flag). A model that does not load
// fails the case, it does not skip; loaded once for the process.
class VocabTokenizer final : public Tokenizer {
public:
    bool loaded() const { return vocab() != nullptr; }

    std::vector<int> encode(std::string_view text) override {
        const llama_vocab* v = vocab();
        if (v == nullptr) return {};
        std::vector<llama_token> buf(text.size() + 8);
        int n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()), buf.data(),
                               static_cast<int32_t>(buf.size()), /*add_special=*/false,
                               /*parse_special=*/true);
        if (n < 0) {
            buf.resize(static_cast<size_t>(-n));
            n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()), buf.data(),
                               static_cast<int32_t>(buf.size()), false, true);
        }
        if (n <= 0) return {};
        buf.resize(static_cast<size_t>(n));
        return std::vector<int>(buf.begin(), buf.end());
    }
    std::string decode(const std::vector<int>& ids) override {
        std::string out;
        for (int id : ids) out += decode_one(id);
        return out;
    }
    std::string decode_one(int id) override {
        const llama_vocab* v = vocab();
        if (v == nullptr) return {};
        char buf[256];
        const int k = llama_token_to_piece(v, id, buf, sizeof buf, /*lstrip=*/0,
                                          /*special=*/true);
        return k > 0 ? std::string(buf, static_cast<size_t>(k)) : std::string();
    }
    int eos_id() const override {
        const llama_vocab* v = vocab();
        return v == nullptr ? 0 : llama_vocab_eos(v);
    }

private:
    static const llama_vocab* vocab() {
        static const llama_vocab* v = [] {
            ggml_log_callback prev_cb = nullptr;
            void*             prev_ud = nullptr;
            llama_log_get(&prev_cb, &prev_ud);
            llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
            llama_model_params mp = llama_model_default_params();
            mp.vocab_only         = true;
            static ggml_backend_dev_t no_devices[1] = { nullptr };   // no device enumerated
            mp.devices                              = no_devices;
            llama_model* m = llama_model_load_from_file(ARCINT_LLAMA_VOCAB_GGUF, mp);
            llama_log_set(prev_cb, prev_ud);
            if (m == nullptr) return static_cast<const llama_vocab*>(nullptr);
            return llama_model_get_vocab(m);   // kept for the process
        }();
        return v;
    }
};
#endif

// ------------------------------------------------------------------ backend
//
// The model of these fixtures: exact (text, id) segments in order, exactly as
// `drive` hands them out, one FinishReason out, the stub template's render.
// The ids are the model's; the tokenizer is the fixture's own.
class PiecesBackend final : public Backend {
public:
    explicit PiecesBackend(Tokenizer& tok) : tok_(tok) {
        st_.id          = "stub";
        st_.served_id   = "stub";
        st_.loaded      = true;
        st_.stub        = true;
        st_.n_ctx       = 4096;
        st_.n_ctx_train = 262144;
    }

    ModelStatus                                   st_;
    std::vector<std::pair<std::string, int>>      pieces;
    std::map<int, std::vector<std::pair<std::string, int>>> by_slot;   // a lane's own sequence
    FinishReason                                  reason = FinishReason::Stop;
    bool         renderer = false;                                   // token mode's material probe
    std::string  renderer_hash_value = "sha256:" + std::string(64, 'a');

    const ModelStatus& status() const override { return st_; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest& req) const override {
        return render_chatml_stub(req);
    }
    bool renderer_capable() const override { return renderer; }
    std::string renderer_hash() const override {
        return renderer ? renderer_hash_value : std::string();
    }

    FinishReason generate(const GenerationInput& in, int slot, const TokenCallback& on_piece,
                          GenerationStats& stats) override {
        const std::vector<int> prompt_ids =
            !in.prompt_ids_text.empty() ? in.prompt_ids_text : tok_.encode(in.prompt);
        stats.prompt_tokens = static_cast<int>(prompt_ids.size());
        const std::vector<std::pair<std::string, int>>* seq = &pieces;
        if (!by_slot.empty()) {
            const auto it = by_slot.find(slot);
            if (it != by_slot.end()) seq = &it->second;
        }
        for (const auto& [text, id] : *seq) {
            const Control c = on_piece(text, id);
            ++stats.completion_tokens;
            if (c == Control::Stop) return FinishReason::Stop;
            if (c == Control::Cancel) {
                stats.abort_cause = AbortCause::ClientGone;
                return FinishReason::Abort;
            }
        }
        return reason;
    }

private:
    Tokenizer& tok_;
};

// --------------------------------------------------------------- the fixture
//
// One lane, the store when a case asks for it, and the two-lane shape of
// tests/test_lanes.cpp when a case asks for that.
template <class Tok>
struct FixtureT {
    Config                                 cfg;
    Tok                                    tok;
    PiecesBackend                          backend;
    SlotPool                               slots{2};
    Context                                ctx;
    std::vector<std::unique_ptr<SlotPool>> pools;

    explicit FixtureT(int n_ctx = 4096) : backend(tok) {
        cfg.stub = true;
        backend.st_.n_ctx = n_ctx;
        ctx.cfg     = &cfg;
        ctx.backend = &backend;
        ctx.slots   = &slots;
    }

    // The process's store: the limits every continuation case runs under.
    void with_store() {
        ctx.responses = std::make_shared<api::ResponseStore>(
            api::ResponseStore::Limits{32, 1ull << 20, 600});
    }

    // Two named lanes, each with its own pool and backend sequence.
    void two_lanes() {
        cfg.served_model_name = "agent";
        cfg.lane_names        = {"agent", "sub"};
        cfg.lane_ctx          = {512, 256};
        cfg.parallel          = 2;
        backend.st_.served_id = "agent";
        backend.st_.n_ctx     = 512;
        ctx.lanes             = api::make_lanes(cfg, pools);
    }
};

using Fixture = FixtureT<TableTokenizer>;

// ----------------------------------------------------------- request bodies
json first_turn(const std::string& input = "hi") {
    return json{{"model", "stub"}, {"input", input}};
}

json next_turn(const std::string& id, const std::string& input = "next") {
    return json{{"model", "stub"}, {"previous_response_id", id}, {"input", input}};
}

// The refusal's fields, under guards: a missing key is a failed CHECK.
std::string str_field(const json& v, const std::string& key, const char* what) {
    if (!v.is_object() || !v.contains(key) || !v[key].is_string()) {
        t::fail(__FILE__, __LINE__, std::string(what) + ": no string key '" + key + "'");
        return {};
    }
    return v[key].get<std::string>();
}

bool bool_field(const json& v, const std::string& key, const char* what) {
    if (!v.is_object() || !v.contains(key) || !v[key].is_boolean()) {
        t::fail(__FILE__, __LINE__, std::string(what) + ": no boolean key '" + key + "'");
        return false;
    }
    return v[key].get<bool>();
}

int int_field(const json& v, const std::string& key, const char* what) {
    if (!v.is_object() || !v.contains(key) || !v[key].is_number_integer()) {
        t::fail(__FILE__, __LINE__, std::string(what) + ": no integer key '" + key + "'");
        return -1;
    }
    return v[key].get<int>();
}

int element_int(const json& v, size_t i, const char* what) {
    if (!v.is_array() || i >= v.size() || !v[i].is_number_integer()) {
        t::fail(__FILE__, __LINE__, std::string(what) + ": no integer at " + std::to_string(i));
        return -1;
    }
    return v[i].get<int>();
}

// Whether the key appears anywhere in the tree: no event of the stream may
// carry it where the item does not put it.
bool has_key(const json& v, const std::string& key) {
    if (v.is_object()) {
        if (v.contains(key)) return true;
        for (auto it = v.begin(); it != v.end(); ++it)
            if (has_key(it.value(), key)) return true;
        return false;
    }
    if (v.is_array()) {
        for (const json& e : v)
            if (has_key(e, key)) return true;
    }
    return false;
}

// ------------------------------------------------------------ prepare and run
template <class F>
bool prepare_turn(F& fx, const json& body, PreparedResponse& out) {
    ResponseRequest r;
    const auto err = api::parse_response_request(body, r);
    CHECK(!err.has_value());
    if (err.has_value()) return false;
    const auto prep_err = api::prepare_response(fx.ctx, std::move(r), out);
    CHECK(!prep_err.has_value());
    return !prep_err.has_value();
}

template <class F>
bool run_turn(F& fx, PreparedResponse& prep, json& body, int slot = 0) {
    const api::HttpResult res = api::run_response(fx.ctx, prep, slot);
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return false;
    body = res.body;
    return true;
}

// ------------------------------------------------------------- the SSE frames
struct Sse {
    std::vector<std::pair<std::string, json>> events;
    bool                                      done = false;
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
        const size_t      nl   = frame.find('\n');
        const std::string name = frame.substr(7, nl - 7);
        const size_t      data = frame.find("data: ", nl);
        if (data == std::string::npos) {
            t::fail(__FILE__, __LINE__, "SSE frame without data: line: " + frame);
            continue;
        }
        std::string payload = frame.substr(data + 6);
        while (!payload.empty() && payload.back() == '\n') payload.pop_back();
        json body = json::parse(payload, nullptr, /*allow_exceptions=*/false);
        if (body.is_discarded()) {
            t::fail(__FILE__, __LINE__, "SSE payload is not JSON: " + payload);
            continue;
        }
        out.events.emplace_back(name, std::move(body));
    }
    return out;
}

template <class F>
Sse stream_turn(F& fx, const PreparedResponse& prep, int slot = 0) {
    std::vector<std::string> frames;
    api::stream_response(fx.ctx, prep, slot, [&](std::string_view frame) {
        frames.emplace_back(frame);
        return true;
    });
    return parse_sse(frames);
}

const json* event_body(const Sse& s, const std::string& type) {
    for (const auto& [name, body] : s.events)
        if (name == type) return &body;
    return nullptr;
}

// The resource of the terminal event (completed, incomplete or failed).
const json* terminal_resource(const Sse& s) {
    for (size_t i = s.events.size(); i > 0; --i) {
        const std::string& name = s.events[i - 1].first;
        if (name != "response.completed" && name != "response.incomplete" &&
            name != "response.failed")
            continue;
        const json& body = s.events[i - 1].second;
        if (!body.is_object() || !body.contains("response") || !body["response"].is_object()) {
            t::fail(__FILE__, __LINE__, "the terminal event has no response object");
            return nullptr;
        }
        return &body["response"];
    }
    t::fail(__FILE__, __LINE__, "no terminal event in the stream");
    return nullptr;
}

// The ids a spliced continuation must serve: the stored prompt ids, the ids the
// model emitted for the stored turn, then the tokenizer's ids of the tail the
// stored prompt and the emitted text do not cover.
std::vector<int> spliced_ids(const std::vector<int>& ids1, const std::vector<int>& sampled,
                             const std::string& prompt, const std::string& emitted,
                             const std::string& rendered, Tokenizer& tok) {
    std::vector<int> out = ids1;
    out.insert(out.end(), sampled.begin(), sampled.end());
    if (rendered.size() < prompt.size() + emitted.size()) return {};   // the turn's shape
    const std::vector<int> tail = tok.encode(
        std::string_view(rendered).substr(prompt.size() + emitted.size()));
    out.insert(out.end(), tail.begin(), tail.end());
    return out;
}

// The stored entry a hand-built chain uses: prompt and prefix_hash are a real
// render, so the continuation's prefix check passes; prompt_ids are the ids of
// that render; the output half is one finished assistant message. No output
// token ids: that is the field this item adds.
template <class F>
std::shared_ptr<api::StoredResponse> hand_entry(F& fx, const std::string& id) {
    ChatRequest empty;
    auto        e = std::make_shared<api::StoredResponse>();
    e->id          = id;
    e->lane        = -1;
    e->status      = "completed";
    e->chat        = empty;
    e->prompt      = fx.backend.render_chat(empty);
    e->prefix_hash = api::sha256_hex(e->prompt);
    e->prompt_ids  = fx.tok.encode(e->prompt);
    e->output_items = json::array({json{{"type", "message"},
                                        {"id", "msg-hand"},
                                        {"role", "assistant"},
                                        {"status", "completed"},
                                        {"content", json::array({{{"type", "output_text"},
                                                                  {"text", "ok"}}})}}});
    return e;
}

// ---------------------------------------------- the recorded word's two forms
// The recorded run for " welches": the 1.8.1 tokenizer made three ids of it
// (220, 31889, 590) where the model samples one (171256). A RULE fixture: the
// real vocabularies are not in the test tree, so the ids are the recorded ones.
void recorded_word(TableTokenizer& tok) {
    tok.table   = {{" welches", {220, 31889, 590}}};
    tok.decoded = {{171256, " welches"}};
}

// The same word as the model emits it: one segment carrying the sampled id.
std::vector<std::pair<std::string, int>> recorded_pieces() {
    return {{" welches", 171256}};
}

// The reasoning form: the model opens the think block, reasons, closes it and
// answers. The request thinks, so the split reads the block as reasoning.
std::vector<std::pair<std::string, int>> reasoning_pieces() {
    return {{std::string(markers::kThinkOpen), 1},
            {"counting the rods ", 2},
            {std::string(markers::kThinkClose), 3},
            {"answer welches", 4}};
}

json thinking_turn(const std::string& input = "hi") {
    json b = first_turn(input);
    b["reasoning"] = json{{"effort", "high"}};
    return b;
}

json thinking_next_turn(const std::string& id) {
    json b = next_turn(id);
    b["reasoning"] = json{{"effort", "high"}};
    return b;
}

// ------------------------------------------------------------ the child's log
// The process-wide log guard is observable only in a fresh process: the runner
// is one process, and by the time these cases run earlier cases have already
// fallen back with the same reason words, so a fork's copy of that state would
// print nothing. The child is therefore this binary re-executed, filtered to its
// own case name (the runner's filter is a substring match) with a marker; the
// marked process runs the case's fixture work and nothing else.
constexpr const char* kLogChildMarker = "ARCINT_OUTIDS_LOG_CHILD";

bool log_child() { return std::getenv(kLogChildMarker) != nullptr; }

// Spawns the marked child with stderr on a pipe and returns what it wrote. Its
// exit status is the runner's: a fixture failure inside it fails this case.
std::string child_log(const char* case_name) {
    int fds[2];
    if (pipe(fds) != 0) {
        t::fail(__FILE__, __LINE__, "pipe failed");
        return {};
    }
    const pid_t pid = fork();
    if (pid < 0) {
        t::fail(__FILE__, __LINE__, "fork failed");
        return {};
    }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        setenv(kLogChildMarker, "1", 1);
        const char* exe = "/proc/self/exe";
        char* const argv[] = {const_cast<char*>(exe), const_cast<char*>(case_name), nullptr};
        execv(exe, argv);
        _exit(127);   // the exec failed: the parent's status check reports it
    }
    close(fds[1]);
    std::string msg;
    char        buf[512];
    for (ssize_t n; (n = read(fds[0], buf, sizeof buf)) > 0;)
        msg.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int st = 0;
    CHECK_EQ(waitpid(pid, &st, 0), pid);
    CHECK(WIFEXITED(st));
    CHECK_EQ(WEXITSTATUS(st), 0);
    return msg;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    size_t                   at = 0;
    while (at < text.size()) {
        const size_t nl = text.find('\n', at);
        if (nl == std::string::npos) {
            out.push_back(text.substr(at));
            break;
        }
        out.push_back(text.substr(at, nl - at));
        at = nl + 1;
    }
    return out;
}

// The fallback's line, verbatim: the reason word after this prefix.
const std::string kFallbackPrefix = "continuation re-tokenized, stored output ids not used: ";

std::vector<std::string> fallback_lines(const std::string& msg) {
    std::vector<std::string> out;
    for (const std::string& l : lines_of(msg))
        if (l.find(kFallbackPrefix) != std::string::npos) out.push_back(l);
    return out;
}

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// A line the child writes for the parent: the id its own turn minted.
std::string child_marker(const std::string& msg, const std::string& tag) {
    for (const std::string& l : lines_of(msg))
        if (l.rfind(tag, 0) == 0) return l.substr(tag.size());
    return {};
}

// Test 10's fixture work, run in the marked child: two reasons, each fallen
// back twice in the same fresh process.
void log_reason_body() {
    log::set_level(log::Level::Info);
    // no-ids: the hand-built entry keeps prompt ids and no output ids.
    {
        Fixture fx;
        fx.with_store();
        fx.ctx.responses->put(hand_entry(fx, "hand-1"));
        PreparedResponse a;
        PreparedResponse b;
        prepare_turn(fx, next_turn("hand-1"), a);
        prepare_turn(fx, next_turn("hand-1"), b);
    }
    // render-differs: the stored reasoning is not replayed before the new user
    // message.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = reasoning_pieces();
        PreparedResponse p1;
        json             b1;
        if (!prepare_turn(fx, thinking_turn(), p1)) return;
        if (!run_turn(fx, p1, b1)) return;
        const std::string id = str_field(b1, "id", "turn 1");
        if (id.empty()) return;
        std::fprintf(stderr, "CHILD-ID %s\n", id.c_str());
        PreparedResponse a;
        PreparedResponse b;
        prepare_turn(fx, thinking_next_turn(id), a);
        prepare_turn(fx, thinking_next_turn(id), b);
    }
}

// Test 11's: the spliced route prepares the same continuation twice.
void log_splice_body() {
    log::set_level(log::Level::Info);
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();
    PreparedResponse p1;
    json             b1;
    if (!prepare_turn(fx, first_turn(), p1)) return;
    if (!run_turn(fx, p1, b1)) return;
    const std::string id = str_field(b1, "id", "turn 1");
    if (id.empty()) return;
    PreparedResponse a;
    PreparedResponse b;
    prepare_turn(fx, next_turn(id), a);
    prepare_turn(fx, next_turn(id), b);
}

}  // namespace

// ------------------------------------------------------ the continuation ids
//
// Turn 1 is prepared and run, so remember() stores it; turn 2 is prepared over
// the store. R is the turn-2 render, P the turn-1 prompt, O the turn-1 emitted
// text, S the model's ids for that text: the spliced turn's ids are
// ids1 + S + encode(R.substr(|P| + |O|)), and the base's are encode(R).

TEST(outids_sampled_split_continues_with_the_sampled_ids) {
#ifdef ARCINT_LLAMA_VOCAB_GGUF
    FixtureT<VocabTokenizer> fx;
    fx.with_store();
    CHECK(fx.tok.loaded());   // a vocabulary that does not load fails the case
    if (!fx.tok.loaded()) return;

    // The fixture's word, from the vocabulary itself: one id as a whole, two
    // ids as the model's split. The guards are on the vocabulary, so a
    // vocabulary that spells this word differently fails here instead of
    // reporting an ids mismatch it did not have.
    const std::string      W = " fuse";
    const std::vector<int> C = fx.tok.encode(W);
    std::vector<int>       S = fx.tok.encode(" fus");
    const std::vector<int> tail_ids = fx.tok.encode("e");
    S.insert(S.end(), tail_ids.begin(), tail_ids.end());
    std::string cat;
    for (int id : S) cat += fx.tok.decode_one(id);
    CHECK_EQ(cat, W);
    CHECK(S != C);
    for (int id : S) CHECK(id >= 0);
    if (cat != W || S == C || S.empty()) return;

    fx.backend.pieces.clear();
    for (int id : S) fx.backend.pieces.emplace_back(fx.tok.decode_one(id), id);

    PreparedResponse p1;
    json             b1;
    if (!prepare_turn(fx, first_turn(), p1)) return;
    if (!run_turn(fx, p1, b1)) return;
    std::string O;
    for (const auto& [text, id] : fx.backend.pieces) O += text;

    const std::string id     = str_field(b1, "id", "turn 1");
    const std::string P      = p1.chat.input.prompt;
    const std::vector<int> ids1 = p1.chat.input.prompt_ids_text;
    if (id.empty()) return;

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn(id), p2)) return;
    const std::string R = p2.chat.input.prompt;
    CHECK(R.rfind(P + O, 0) == 0);   // the template's replay keeps the turn's bytes
    const std::vector<int> E = spliced_ids(ids1, S, P, O, R, fx.tok);
    CHECK_EQ(p2.chat.input.prompt_ids_text, E);
    CHECK_EQ(p2.chat.prompt_tokens, static_cast<int>(E.size()));
#else
    // A build without the pinned tree's vocabulary cannot run the path proof;
    // a silent pass would hide the gap, so it is a skip the runner counts (a
    // build with --max-skips 0 fails on it instead of passing quietly).
    t::skip("no vocab-only GGUF in this build: ARCINT_LLAMA_VOCAB_GGUF is undefined");
#endif
}

TEST(outids_recorded_whole_word_continues_with_the_sampled_id) {
    // A rule case on the recorded ids: the real vocabulary is not in the test
    // tree, so the table holds the recorded run (three ids) and the model
    // samples the one id the tokenizer does not make.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();
    CHECK_EQ(fx.tok.decode_one(171256), std::string(" welches"));

    PreparedResponse p1;
    json             b1;
    if (!prepare_turn(fx, first_turn(), p1)) return;
    if (!run_turn(fx, p1, b1)) return;
    const std::string id = str_field(b1, "id", "turn 1");
    if (id.empty()) return;
    const std::string      P    = p1.chat.input.prompt;
    const std::vector<int> ids1 = p1.chat.input.prompt_ids_text;
    const std::string      O    = " welches";
    const std::vector<int> S    = {171256};

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn(id), p2)) return;
    const std::string R = p2.chat.input.prompt;
    const std::vector<int> E = spliced_ids(ids1, S, P, O, R, fx.tok);
    CHECK_EQ(p2.chat.input.prompt_ids_text, E);
}

TEST(outids_control_same_tokenization_is_unchanged) {
    // The control: a tokenizer whose ids agree with the model's. The splice has
    // nothing to change, and its ids are the plain tokenisation of the render.
    Fixture fx;
    fx.with_store();
    fx.backend.pieces = {{"o", int('o')}, {"k", int('k')}};

    PreparedResponse p1;
    json             b1;
    if (!prepare_turn(fx, first_turn(), p1)) return;
    if (!run_turn(fx, p1, b1)) return;
    const std::string id = str_field(b1, "id", "turn 1");
    if (id.empty()) return;
    const std::string      P    = p1.chat.input.prompt;
    const std::vector<int> ids1 = p1.chat.input.prompt_ids_text;
    const std::string      O    = "ok";
    const std::vector<int> S    = {int('o'), int('k')};

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn(id), p2)) return;
    const std::string      R = p2.chat.input.prompt;
    const std::vector<int> E = spliced_ids(ids1, S, P, O, R, fx.tok);
    CHECK_EQ(p2.chat.input.prompt_ids_text, fx.tok.encode(R));
    CHECK_EQ(p2.chat.input.prompt_ids_text, E);
}

TEST(outids_streamed_turn_stores_the_same_ids) {
    // The streamed route retains the same ids through remember(): the emit
    // carries every segment's id, so the stored turn and the non-streamed one
    // continue alike.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();

    PreparedResponse p1;
    json body = first_turn();
    body["stream"] = true;
    if (!prepare_turn(fx, body, p1)) return;
    const Sse s = stream_turn(fx, p1);
    const json* resource = terminal_resource(s);
    if (resource == nullptr) return;
    CHECK_EQ(str_field(*resource, "status", "the terminal resource"), std::string("completed"));
    const std::string id = str_field(*resource, "id", "the terminal resource");
    if (id.empty()) return;
    const std::string      P    = p1.chat.input.prompt;
    const std::vector<int> ids1 = p1.chat.input.prompt_ids_text;
    const std::string      O    = " welches";
    const std::vector<int> S    = {171256};

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn(id), p2)) return;
    const std::string      R = p2.chat.input.prompt;
    const std::vector<int> E = spliced_ids(ids1, S, P, O, R, fx.tok);
    CHECK_EQ(p2.chat.input.prompt_ids_text, E);
}

TEST(outids_token_mode_turn_stores_them_too) {
    // Token mode keeps the ids too: the turn's two hashes are the gateway's, and
    // the store is the same one, so the continuation's ids are the spliced ones
    // in token mode as in text mode.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();
    fx.backend.renderer = true;

    // Turn 1: the served prompt's hash, then the token-mode request that
    // streams and is stored.
    PreparedResponse probe1;
    if (!prepare_turn(fx, first_turn(), probe1)) return;
    const std::string hash1 = "sha256:" + api::sha256_hex(probe1.chat.input.prompt);

    json token1 = first_turn();
    token1["stream"] = true;
    token1["arcint"] = json{{"v", 1},
                            {"token_mode", true},
                            {"renderer_hash", fx.backend.renderer_hash_value},
                            {"render", {{"prompt_sha256", hash1}}}};
    PreparedResponse p1;
    if (!prepare_turn(fx, token1, p1)) return;
    const Sse  s1       = stream_turn(fx, p1);
    const json* resource = terminal_resource(s1);
    if (resource == nullptr) return;
    const std::string id = str_field(*resource, "id", "the terminal resource");
    if (id.empty()) return;
    const std::string      P    = p1.chat.input.prompt;
    const std::vector<int> ids1 = p1.chat.input.prompt_ids_text;
    const std::string      O    = " welches";
    const std::vector<int> S    = {171256};

    // Turn 2: its own prompt's hash, then the token-mode continuation.
    PreparedResponse probe2;
    if (!prepare_turn(fx, next_turn(id), probe2)) return;
    const std::string hash2 = "sha256:" + api::sha256_hex(probe2.chat.input.prompt);

    json token2 = next_turn(id);
    token2["stream"] = true;
    token2["arcint"] = json{{"v", 1},
                            {"token_mode", true},
                            {"renderer_hash", fx.backend.renderer_hash_value},
                            {"render", {{"prompt_sha256", hash2}}}};
    PreparedResponse p2;
    if (!prepare_turn(fx, token2, p2)) return;
    const std::string      R = p2.chat.input.prompt;
    const std::vector<int> E = spliced_ids(ids1, S, P, O, R, fx.tok);
    CHECK_EQ(p2.chat.input.prompt_ids_text, E);
}

// ------------------------------------------------------------- the fallbacks

TEST(outids_text_mismatch_falls_back) {
    // The template rewrote the stored turn: the reasoning the model emitted is
    // not replayed before a new user message, so the render does not start with
    // the stored prompt plus the emitted text. The turn is tokenised as today.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = reasoning_pieces();

    PreparedResponse p1;
    json             b1;
    if (!prepare_turn(fx, thinking_turn(), p1)) return;
    if (!run_turn(fx, p1, b1)) return;
    // The fixture's own guard: the split saw the block, so the stored half has
    // a reasoning item and the answer is the message's text alone.
    const json* output = nullptr;
    if (b1.is_object() && b1.contains("output") && b1["output"].is_array()) output = &b1["output"];
    CHECK(output != nullptr);
    if (output == nullptr) return;
    CHECK(output->size() >= 2u);
    if (output->size() < 2u) return;
    const std::string id = str_field(b1, "id", "turn 1");
    if (id.empty()) return;
    const std::string F = p1.chat.input.prompt;
    std::string       O;
    for (const auto& [piece, token_id] : fx.backend.pieces) O += piece;

    PreparedResponse p2;
    if (!prepare_turn(fx, thinking_next_turn(id), p2)) return;
    const std::string R = p2.chat.input.prompt;
    // The fixture's own guard: the render really did not replay the stored
    // turn's block, so this case is the render-differs class and not a splice.
    CHECK(R.rfind(F + O, 0) != 0);
    CHECK_EQ(p2.chat.input.prompt_ids_text, fx.tok.encode(R));
}

TEST(outids_partial_segment_keeps_no_ids) {
    // A stop sequence cuts the last piece, so drive hands a part of one with no
    // id: the turn's ids are not complete and the entry keeps none. The
    // continuation is tokenised as today.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = {{" welches", 171256}, {" answer", 9}};

    PreparedResponse p1;
    if (!prepare_turn(fx, first_turn(), p1)) return;
    // The Responses body has no stop field (the request mapping refuses an
    // unknown key), so the sampler the request runs with carries the stop
    // sequence: this is the Responses route's only way to cut, and drive's stop
    // matcher is the one the server uses.
    p1.chat.input.sampler.stop = {"wer"};
    json b1;
    if (!run_turn(fx, p1, b1)) return;
    CHECK_EQ(str_field(b1, "status", "turn 1"), std::string("completed"));
    const json* output = nullptr;
    if (b1.is_object() && b1.contains("output") && b1["output"].is_array()) output = &b1["output"];
    CHECK(output != nullptr && !output->empty());
    if (output == nullptr || output->empty()) return;
    const json& item = (*output)[0];
    if (!item.is_object() || !item.contains("content") || !item["content"].is_array() ||
        item["content"].empty())
        return;
    const json& part = item["content"][0];
    CHECK_EQ(str_field(part, "text", "the cut turn's text"), std::string(" welches ans"));
    const std::string id = str_field(b1, "id", "turn 1");
    if (id.empty()) return;

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn(id), p2)) return;
    const std::string R = p2.chat.input.prompt;
    CHECK_EQ(p2.chat.input.prompt_ids_text, fx.tok.encode(R));
}

TEST(outids_truncated_turn_falls_back) {
    // truncation: "auto" drops a reasoning block in this turn, so the prompt the
    // turn serves is not the render the stored prompt and the emitted text lead
    // into. The turn is tokenised as today.
    //
    // The shape: the stored turn has no reasoning (its prompt holds none), and
    // the block the fit pass drops is the one this turn's own tail items carry,
    // so the render still starts with the stored prompt plus the emitted text
    // and only the dropped block makes the continuation fall back.
    const std::string kReached = std::string(400, 'R');

    Fixture probe;   // the same renderer and tokenizer, for the two counts
    recorded_word(probe.tok);
    {
        ChatRequest full;
        ChatMessage u;
        u.role    = "user";
        u.content = "hi";
        ChatMessage a1;
        a1.role    = "assistant";
        a1.content = " welches";
        ChatMessage a2;
        a2.role      = "assistant";
        a2.content   = "x";
        a2.reasoning = kReached;
        full.messages = {u, a1, a2};
        const int tokens_full =
            static_cast<int>(probe.tok.encode(probe.backend.render_chat(full)).size());
        full.messages[2].reasoning.clear();
        const int tokens_dropped =
            static_cast<int>(probe.tok.encode(probe.backend.render_chat(full)).size());
        // The fixture's own shape: the block is real bytes, so its drop alone
        // brings the prompt under the fit limit.
        CHECK(tokens_full > tokens_dropped);
        if (tokens_full <= tokens_dropped) return;
        // The fit reserve the request runs at: 256, no max_output_tokens named.
        Fixture fx(tokens_dropped + 256);
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();

        PreparedResponse p1;
        json             b1;
        if (!prepare_turn(fx, first_turn(), p1)) return;
        if (!run_turn(fx, p1, b1)) return;
        const std::string id = str_field(b1, "id", "turn 1");
        if (id.empty()) return;

        json b2 = next_turn(id);
        b2["truncation"] = "auto";
        b2["input"] = json::array({
            json{{"type", "reasoning"},
                 {"content",
                  json::array({{{"type", "reasoning_text"}, {"text", kReached}}})}},
            json{{"type", "message"},
                 {"role", "assistant"},
                 {"content", json::array({{{"type", "output_text"}, {"text", "x"}}})}},
        });
        PreparedResponse p2;
        if (!prepare_turn(fx, b2, p2)) return;
        // The fixture's own guards: exactly the tail block went, and the render
        // still starts with the stored prompt plus the emitted text — that is
        // what makes the dropped block, not the bytes, the fallback's cause.
        CHECK_EQ(p2.chat.truncation.blocks_dropped, 1);
        const std::string F = p1.chat.input.prompt;
        const std::string R = p2.chat.input.prompt;
        CHECK(R.rfind(F + " welches", 0) == 0);
        CHECK_EQ(p2.chat.input.prompt_ids_text, fx.tok.encode(R));
    }
}

TEST(outids_entry_without_ids_falls_back) {
    // An entry built without output ids: the continuation has no ids to splice
    // and is tokenised as today. Its prompt and prefix hash are a real render,
    // so the prefix check passes and this is the ids that fail, not the chain.
    Fixture fx;
    fx.with_store();
    fx.ctx.responses->put(hand_entry(fx, "hand-1"));

    PreparedResponse p2;
    if (!prepare_turn(fx, next_turn("hand-1"), p2)) return;
    const std::string R = p2.chat.input.prompt;
    CHECK_EQ(p2.chat.input.prompt_ids_text, fx.tok.encode(R));
}

// ---------------------------------------------------------- the fallback log

TEST(outids_fallback_logs_once_a_process_a_reason) {
    // Two reasons, each fallen back twice: the INFO line is one a process a
    // reason word, so the marked process writes exactly two of them, and each
    // names the stored id and the reason word.
    if (log_child()) {
        log_reason_body();
        return;
    }
    const std::string msg = child_log("outids_fallback_logs_once_a_process_a_reason");
    const std::string id = child_marker(msg, "CHILD-ID ");
    CHECK(!id.empty());
    if (id.empty()) return;
    const std::vector<std::string> hits = fallback_lines(msg);
    CHECK_EQ(hits.size(), size_t(2));
    if (hits.size() != 2) return;
    const std::string no_ids =
        "no-ids (previous_response_id hand-1); logged once a process for this reason";
    const std::string differs = "render-differs (previous_response_id " + id +
                               "); logged once a process for this reason";
    CHECK(ends_with(hits[0], no_ids) || ends_with(hits[1], no_ids));
    CHECK(ends_with(hits[0], differs) || ends_with(hits[1], differs));
}

TEST(outids_splice_logs_nothing) {
    // The spliced route is the quiet one: nothing is written for it, so the
    // fallback's line cannot appear in a process that only splices.
    if (log_child()) {
        log_splice_body();
        return;
    }
    const std::string msg = child_log("outids_splice_logs_nothing");
    CHECK_EQ(fallback_lines(msg).size(), size_t(0));
}

// -------------------------------------------------------- the two client keys
//
// arcint.return_output_ids is a request field of the arcint object; the reply
// carries arcint.output_ids_stored on the terminal resource of a turn that
// asked for the field, and arcint.output_ids when the request asked for the
// ids themselves and the turn's ids are complete.

TEST(outids_return_output_ids_non_streamed) {
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();

    json body = first_turn();
    body["arcint"] = json{{"v", 1}, {"return_output_ids", true}};
    PreparedResponse p1;
    if (!prepare_turn(fx, body, p1)) return;
    json b1;
    if (!run_turn(fx, p1, b1)) return;
    const json* a = nullptr;
    if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
    CHECK(a != nullptr);
    if (a == nullptr) return;
    CHECK_EQ(int_field(*a, "v", "the arcint object"), 1);
    CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), true);
    CHECK(a->contains("output_ids") && (*a)["output_ids"].is_array());
    if (!a->contains("output_ids") || !(*a)["output_ids"].is_array()) return;
    const json& ids = (*a)["output_ids"];
    CHECK_EQ(ids.size(), size_t(1));
    if (ids.size() == 1) CHECK_EQ(element_int(ids, 0, "the turn's ids"), 171256);
}

TEST(outids_return_output_ids_streamed) {
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = recorded_pieces();

    json body = first_turn();
    body["stream"] = true;
    body["arcint"] = json{{"v", 1}, {"return_output_ids", true}};
    PreparedResponse p1;
    if (!prepare_turn(fx, body, p1)) return;
    const Sse  s        = stream_turn(fx, p1);
    const json* resource = terminal_resource(s);
    if (resource == nullptr) return;
    CHECK_EQ(str_field(*resource, "status", "the terminal resource"), std::string("completed"));
    const json* a = nullptr;
    if (resource->contains("arcint") && (*resource)["arcint"].is_object())
        a = &(*resource)["arcint"];
    CHECK(a != nullptr);
    if (a == nullptr) return;
    CHECK_EQ(bool_field(*a, "output_ids_stored", "the terminal arcint object"), true);
    CHECK(a->contains("output_ids") && (*a)["output_ids"].is_array());
    if (!a->contains("output_ids") || !(*a)["output_ids"].is_array()) return;
    const json& ids = (*a)["output_ids"];
    CHECK_EQ(ids.size(), size_t(1));
    if (ids.size() == 1) CHECK_EQ(element_int(ids, 0, "the turn's ids"), 171256);

    // No non-terminal resource carries either key, whatever the request asked.
    for (const auto& [name, event] : s.events) {
        if (name == "response.completed" || name == "response.incomplete" ||
            name == "response.failed")
            continue;
        CHECK(!has_key(event, "output_ids"));
        CHECK(!has_key(event, "output_ids_stored"));
    }
}

TEST(outids_return_output_ids_is_a_boolean_and_null_when_cut) {
    // A non-boolean is the refusal form arcint.timings has.
    {
        json            bad = first_turn();
        bad["arcint"] = json{{"v", 1}, {"return_output_ids", 1}};
        ResponseRequest r;
        const auto      err = api::parse_response_request(bad, r);
        CHECK(err.has_value());
        if (!err.has_value()) return;
        CHECK_EQ(err->status, 400);
        if (err->status != 400) return;
        const json& envelope = err->body;
        if (!envelope.is_object() || !envelope.contains("error") ||
            !envelope["error"].is_object())
            return;
        const json& e = envelope["error"];
        CHECK_EQ(str_field(e, "message", "the refusal"),
                 std::string("arcint.return_output_ids must be a boolean"));
        CHECK_EQ(str_field(e, "param", "the refusal"), std::string("arcint.return_output_ids"));
    }

    // A turn whose ids are not complete: the key is present and null, and the
    // stored flag is false.
    Fixture fx;
    fx.with_store();
    recorded_word(fx.tok);
    fx.backend.pieces = {{" welches", 171256}, {" answer", 9}};
    json body = first_turn();
    body["arcint"] = json{{"v", 1}, {"return_output_ids", true}};
    PreparedResponse p1;
    if (!prepare_turn(fx, body, p1)) return;
    p1.chat.input.sampler.stop = {"wer"};
    json b1;
    if (!run_turn(fx, p1, b1)) return;
    const json* a = nullptr;
    if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
    CHECK(a != nullptr);
    if (a == nullptr) return;
    CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), false);
    CHECK(a->contains("output_ids") && (*a)["output_ids"].is_null());
}

TEST(outids_stored_flag_follows_the_request_field) {
    // (a) a stored turn without the ids: the flag is true, the array absent.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        json body = first_turn();
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        const json* a = nullptr;
        if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
        CHECK(a != nullptr && !a->contains("output_ids"));
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), true);
    }
    // (b) the same on the streamed route: the terminal resource carries it, the
    // live resources do not.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        json body = first_turn();
        body["stream"] = true;
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        const Sse  s        = stream_turn(fx, p1);
        const json* resource = terminal_resource(s);
        if (resource == nullptr) return;
        const json* a = nullptr;
        if (resource->contains("arcint") && (*resource)["arcint"].is_object())
            a = &(*resource)["arcint"];
        CHECK(a != nullptr);
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the terminal arcint object"), true);
        for (const char* type : {"response.created", "response.in_progress"}) {
            const json* event = event_body(s, type);
            CHECK(event != nullptr);
            if (event == nullptr) return;
            CHECK(!has_key(*event, "output_ids"));
            CHECK(!has_key(*event, "output_ids_stored"));
        }
    }
    // (c) store: false keeps nothing, so the flag is false.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        json body = first_turn();
        body["store"] = false;
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        const json* a = nullptr;
        if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
        CHECK(a != nullptr);
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), false);
    }
    // (d) a turn ended by max_output_tokens is stored: the flag is true.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        fx.backend.reason = FinishReason::Length;
        json body = first_turn();
        body["max_output_tokens"] = 16;
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        CHECK_EQ(str_field(b1, "status", "turn 1"), std::string("incomplete"));
        const json* a = nullptr;
        if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
        CHECK(a != nullptr);
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), true);
    }
    // (e) a context without a store keeps nothing: the flag is false.
    {
        Fixture fx;   // no with_store(): ctx.responses stays null
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        json body = first_turn();
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        const json* a = nullptr;
        if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
        CHECK(a != nullptr);
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), false);
    }
    // (f) a turn whose ids were cut keeps no ids: the flag is false.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = {{" welches", 171256}, {" answer", 9}};
        json body = first_turn();
        body["arcint"] = json{{"v", 1}, {"return_output_ids", false}};
        PreparedResponse p1;
        if (!prepare_turn(fx, body, p1)) return;
        p1.chat.input.sampler.stop = {"wer"};
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        const json* a = nullptr;
        if (b1.is_object() && b1.contains("arcint") && b1["arcint"].is_object()) a = &b1["arcint"];
        CHECK(a != nullptr);
        if (a == nullptr) return;
        CHECK_EQ(bool_field(*a, "output_ids_stored", "the arcint object"), false);
    }
    // (g) without the field the body is today's: no arcint object at all, on
    // both routes — and when today's body does carry one (a timings request),
    // neither key appears in it.
    {
        Fixture fx;
        fx.with_store();
        recorded_word(fx.tok);
        fx.backend.pieces = recorded_pieces();
        PreparedResponse p1;
        if (!prepare_turn(fx, first_turn(), p1)) return;
        json b1;
        if (!run_turn(fx, p1, b1)) return;
        CHECK(!b1.contains("arcint"));

        json stream_body = first_turn();
        stream_body["stream"] = true;
        PreparedResponse p2;
        if (!prepare_turn(fx, stream_body, p2)) return;
        const Sse  s        = stream_turn(fx, p2);
        const json* resource = terminal_resource(s);
        if (resource == nullptr) return;
        CHECK(!has_key(*resource, "arcint"));

        // The other half of R5: a request whose body already carries an arcint
        // object by another key (timings) must not gain either new key.
        json timed = first_turn();
        timed["arcint"] = json{{"v", 1}, {"timings", true}};
        PreparedResponse p3;
        if (!prepare_turn(fx, timed, p3)) return;
        json b3;
        if (!run_turn(fx, p3, b3)) return;
        const json* a3 = nullptr;
        if (b3.is_object() && b3.contains("arcint") && b3["arcint"].is_object())
            a3 = &b3["arcint"];
        CHECK(a3 != nullptr);
        if (a3 == nullptr) return;
        CHECK(!a3->contains("output_ids") && !a3->contains("output_ids_stored"));

        json timed_stream = first_turn();
        timed_stream["stream"] = true;
        timed_stream["arcint"] = json{{"v", 1}, {"timings", true}};
        PreparedResponse p4;
        if (!prepare_turn(fx, timed_stream, p4)) return;
        const Sse  s4       = stream_turn(fx, p4);
        const json* resource4 = terminal_resource(s4);
        if (resource4 == nullptr) return;
        const json* a4 = nullptr;
        if (resource4->contains("arcint") && (*resource4)["arcint"].is_object())
            a4 = &(*resource4)["arcint"];
        CHECK(a4 != nullptr);
        if (a4 == nullptr) return;
        CHECK(!a4->contains("output_ids") && !a4->contains("output_ids_stored"));
    }
}

// ------------------------------------------------------------ memory and lanes

TEST(outids_bytes_count_the_ids_and_lanes_keep_their_own) {
    // The entry's bytes count both id arrays: the same 64 bytes of emitted text
    // as one segment of one id and as 64 segments of 64 ids differ by the 63
    // ids (4 bytes each).
    const std::string emitted(64, 'a');
    uint64_t          bytes_one = 0;
    uint64_t          bytes_many = 0;
    {
        Fixture fx;
        fx.with_store();
        fx.backend.pieces = {{emitted, 1}};
        PreparedResponse p1;
        json             b1;
        if (!prepare_turn(fx, first_turn(), p1)) return;
        if (!run_turn(fx, p1, b1)) return;
        const std::string id = str_field(b1, "id", "turn 1");
        if (id.empty()) return;
        const auto entry = fx.ctx.responses->get(id, -1);
        CHECK(entry != nullptr);
        if (entry == nullptr) return;
        bytes_one = entry->bytes;
    }
    {
        Fixture fx;
        fx.with_store();
        fx.backend.pieces.clear();
        for (int i = 0; i < 64; ++i) fx.backend.pieces.emplace_back(std::string(1, 'a'), i + 1);
        PreparedResponse p1;
        json             b1;
        if (!prepare_turn(fx, first_turn(), p1)) return;
        if (!run_turn(fx, p1, b1)) return;
        const std::string id = str_field(b1, "id", "turn 1");
        if (id.empty()) return;
        const auto entry = fx.ctx.responses->get(id, -1);
        CHECK(entry != nullptr);
        if (entry == nullptr) return;
        bytes_many = entry->bytes;
    }
    const int64_t D = static_cast<int64_t>(bytes_many) - static_cast<int64_t>(bytes_one);
    CHECK(D >= 244 && D <= 260);

    // Two lanes hold two independent id sets: the ids belong to the lane that
    // produced them, and a continuation on another lane is not found.
    Fixture fx;
    fx.with_store();
    fx.two_lanes();
    recorded_word(fx.tok);
    fx.backend.by_slot = {
        {0, {{" welches", 171256}}},
        {1, {{" ", 220}, {"welch", 31889}, {"es", 590}}},
    };

    const std::string lane_ids[2] = {"agent", "sub"};
    const int         lane_seq[2] = {0, 1};
    std::string       entry_id[2];
    std::string       prompt[2];
    std::vector<int>  ids1[2];
    for (int k = 0; k < 2; ++k) {
        PreparedResponse p1;
        json             b1;
        if (!prepare_turn(fx, json{{"model", lane_ids[k]}, {"input", "hi"}}, p1)) return;
        if (!run_turn(fx, p1, b1, lane_seq[k])) return;
        entry_id[k] = str_field(b1, "id", "turn 1");
        if (entry_id[k].empty()) return;
        prompt[k] = p1.chat.input.prompt;
        ids1[k]   = p1.chat.input.prompt_ids_text;
    }
    const std::string O = " welches";

    PreparedResponse agent2;
    if (!prepare_turn(fx, json{{"model", "agent"}, {"previous_response_id", entry_id[0]},
                               {"input", "next"}},
                      agent2))
        return;
    const std::string      R_agent = agent2.chat.input.prompt;
    const std::vector<int> E_agent =
        spliced_ids(ids1[0], {171256}, prompt[0], O, R_agent, fx.tok);
    const std::vector<int>& agent_ids = agent2.chat.input.prompt_ids_text;
    CHECK_EQ(agent_ids, E_agent);
    // The lane's turn holds its own id where the other lane's run would sit.
    if (agent_ids.size() > ids1[0].size()) {
        CHECK_EQ(agent_ids[ids1[0].size()], 171256);
    } else {
        CHECK(false);
    }

    PreparedResponse sub2;
    if (!prepare_turn(fx, json{{"model", "sub"}, {"previous_response_id", entry_id[1]},
                               {"input", "next"}},
                      sub2))
        return;
    const std::string      R_sub = sub2.chat.input.prompt;
    const std::vector<int> E_sub =
        spliced_ids(ids1[1], {220, 31889, 590}, prompt[1], O, R_sub, fx.tok);
    const std::vector<int>& sub_ids = sub2.chat.input.prompt_ids_text;
    CHECK_EQ(sub_ids, E_sub);
    if (sub_ids.size() > ids1[1].size() + 2) {
        CHECK_EQ(sub_ids[ids1[1].size()], 220);
        CHECK_EQ(sub_ids[ids1[1].size() + 1], 31889);
        CHECK_EQ(sub_ids[ids1[1].size() + 2], 590);
    } else {
        CHECK(false);
    }
    for (int id : sub_ids) CHECK(id != 171256);

    // The control: the agent lane's id on the sub lane is not found.
    ResponseRequest wrong;
    const auto      parsed =
        api::parse_response_request(json{{"model", "sub"},
                                         {"previous_response_id", entry_id[0]},
                                         {"input", "next"}},
                                    wrong);
    CHECK(!parsed.has_value());
    if (parsed.has_value()) return;
    PreparedResponse refused;
    const auto      err = api::prepare_response(fx.ctx, std::move(wrong), refused);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    if (!err->body.is_object() || !err->body.contains("error") ||
        !err->body["error"].is_object())
        return;
    CHECK_EQ(str_field(err->body["error"], "code", "the lane refusal"),
             std::string("previous_response_not_found"));
}
