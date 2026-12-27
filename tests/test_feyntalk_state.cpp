#include "harness.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "api/handlers.h"
#include "api/responses.h"
#include "api/responses_state.h"
#include "api/responses_stream.h"
#include "api/tokenize.h"
#include "config.h"
#include "exec/backend.h"
#include "http/server.h"

using json = nlohmann::json;
using namespace lgc;
using namespace lgc::api;

namespace {

struct Harness {
    Config                   cfg;
    std::unique_ptr<Backend> backend;
    SlotPool                 slots;
    Context                  ctx;

    explicit Harness(int n_ctx = 4096, int parallel = 1,
                     ResponseStore::Limits limits = ResponseStore::Limits{})
        : slots(parallel) {
        cfg.n_ctx    = n_ctx;
        cfg.parallel = parallel;
        backend      = make_stub_backend(n_ctx, 0, "stub", {}, SamplerDefaults{}, 1, {}, &cfg);
        ctx.cfg      = &cfg;
        ctx.backend  = backend.get();
        ctx.slots    = &slots;
        ctx.responses = std::make_shared<ResponseStore>(limits);
    }

    HttpResult post_response(const json& body, int* used_slot = nullptr) {
        ResponseRequest req;
        if (auto err = parse_response_request(body, req)) return *err;
        PreparedResponse prep;
        if (auto err = prepare_response(ctx, std::move(req), prep)) return *err;
        SlotPool::Lease lease;
        int             slot = -1;
        if (auto err = acquire_slot(ctx, prep.chat.lane, lease, slot, prep.affinity_slot,
                                    prep.chat.request_id, prep.background_priority)) {
            return responses_busy(*err);
        }
        if (used_slot) *used_slot = slot;
        return run_response(ctx, prep, slot);
    }
};

std::filesystem::path make_temp_dir(const char* prefix) {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path   dir   = fs::temp_directory_path() / (std::string(prefix) + "-" + std::to_string(stamp));
    fs::create_directories(dir);
    return dir;
}

}  // namespace

// ------------------------------------------------------------ B1: session + priority
TEST(feyntalk_session_and_priority_validation_and_echo) {
    Harness h;

    // Invalid session / priority rejected with 400
    {
        ResponseRequest req;
        json b = {{"input", "hi"}, {"arcint", {{"v", 1}, {"session", ""}}}};
        auto err = parse_response_request(b, req);
        CHECK(err.has_value());
        if (err) CHECK_EQ(err->status, 400);
    }
    {
        ResponseRequest req;
        json b = {{"input", "hi"}, {"arcint", {{"v", 1}, {"priority", "urgent"}}}};
        auto err = parse_response_request(b, req);
        CHECK(err.has_value());
        if (err) CHECK_EQ(err->status, 400);
    }

    // Valid session + priority echoed in response arcint object and stored
    json b = {{"input", "hello world"},
              {"arcint", {{"v", 1}, {"session", "sess-alpha"}, {"priority", "interactive"}}}};
    HttpResult r = h.post_response(b);
    CHECK_EQ(r.status, 200);
    CHECK(r.body.contains("arcint"));
    CHECK_EQ(r.body["arcint"]["session"].get<std::string>(), std::string("sess-alpha"));
    CHECK_EQ(r.body["arcint"]["priority"].get<std::string>(), std::string("interactive"));
    const std::string rid = r.body["id"].get<std::string>();
    auto stored = h.ctx.responses->find_stored_any(rid);
    CHECK(stored != nullptr);
    if (stored) {
        CHECK_EQ(stored->session, std::string("sess-alpha"));
        CHECK(!stored->background);
    }
}

TEST(feyntalk_background_priority_prefers_back_slot_and_preserves_kv) {
    // 1. Multi-slot: interactive gets slot 0, background prefers back slot (slot 1).
    {
        Harness h(4096, /*parallel=*/2);
        int     fg_slot = -1;
        int     bg_slot = -1;
        HttpResult r1 = h.post_response(
            {{"input", "interactive turn"},
             {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "interactive"}}}},
            &fg_slot);
        HttpResult r2 = h.post_response(
            {{"input", "background title"},
             {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "background"}}}},
            &bg_slot);
        CHECK_EQ(r1.status, 200);
        CHECK_EQ(r2.status, 200);
        CHECK_EQ(fg_slot, 0);
        CHECK_EQ(bg_slot, 1);
    }

    // 2. Single-slot: background request preserves slot 0's KV/token state so the
    //    following interactive continuation still hits cached tokens!
    {
        Harness h(4096, /*parallel=*/1);
        HttpResult t1 = h.post_response(
            {{"input", "Remember the secret codeword ALBATROSS."},
             {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "interactive"}}}});
        CHECK_EQ(t1.status, 200);
        const std::string rid1 = t1.body["id"].get<std::string>();
        const int cells_after_t1 = h.backend->kv_positions().at(0);
        CHECK(cells_after_t1 > 0);

        // Background turn runs on the same single slot with a completely unrelated prompt.
        HttpResult bg = h.post_response(
            {{"input", "Summarize something unrelated in three words."},
             {"store", false},
             {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "background"}}}});
        CHECK_EQ(bg.status, 200);
        // Slot 0's cells AND exact token prefix MUST be restored to t1's state!
        CHECK_EQ(h.backend->kv_positions().at(0), cells_after_t1);
        auto stored1 = h.ctx.responses->find_stored_any(rid1);
        CHECK(stored1 != nullptr);
        std::vector<uint8_t> kv_check;
        std::vector<int>     tok_check;
        CHECK(h.backend->capture_slot_state(0, stored1->prompt_ids, kv_check, tok_check));
        CHECK_EQ(static_cast<int>(tok_check.size()), cells_after_t1);

        // Next interactive continuation succeeds seamlessly.
        HttpResult t2 = h.post_response(
            {{"previous_response_id", rid1},
             {"input", "What was the codeword?"},
             {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "interactive"}}}});
        CHECK_EQ(t2.status, 200);
    }
}

TEST(feyntalk_background_entries_evicted_before_interactive) {
    ResponseStore::Limits lim;
    lim.entries = 2;
    Harness h(4096, 1, lim);

    HttpResult fg1 = h.post_response(
        {{"input", "interactive one"},
         {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "interactive"}}}});
    HttpResult bg1 = h.post_response(
        {{"input", "background one"},
         {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "background"}}}});
    HttpResult fg2 = h.post_response(
        {{"input", "interactive two"},
         {"arcint", {{"v", 1}, {"session", "s1"}, {"priority", "interactive"}}}});
    CHECK_EQ(fg1.status, 200);
    CHECK_EQ(bg1.status, 200);
    CHECK_EQ(fg2.status, 200);

    // Limit is 2: bg1 must have been evicted first, leaving fg1 and fg2 intact!
    CHECK(h.ctx.responses->find_stored_any(fg1.body["id"].get<std::string>()) != nullptr);
    CHECK(h.ctx.responses->find_stored_any(fg2.body["id"].get<std::string>()) != nullptr);
    CHECK(h.ctx.responses->find_stored_any(bg1.body["id"].get<std::string>()) == nullptr);
}

// ------------------------------------------------------------ B2: arcint.input_ids
TEST(feyntalk_input_ids_accepted_validated_and_served) {
    Harness h(128, 1);

    // Seed stub tokenizer vocabulary with a few words so vocab_size > 5.
    const std::vector<int> ids = h.backend->tokenizer().encode("hello exact token ids");
    CHECK(ids.size() >= 4);

    // Empty input_ids refused
    {
        HttpResult r = h.post_response({{"arcint", {{"v", 1}, {"input_ids", json::array()}}}});
        CHECK_EQ(r.status, 400);
    }

    // Combined with previous_response_id refused
    {
        HttpResult r = h.post_response(
            {{"previous_response_id", "resp-1"}, {"arcint", {{"v", 1}, {"input_ids", ids}}}});
        CHECK_EQ(r.status, 400);
    }

    // Out-of-vocab token id refused
    {
        const int bad_id = h.backend->tokenizer().vocab_size() + 100;
        HttpResult r = h.post_response(
            {{"arcint", {{"v", 1}, {"input_ids", json::array({ids[0], bad_id})}}}});
        CHECK_EQ(r.status, 400);
    }

    // Overflow (>= n_ctx) refused with context_length_exceeded
    {
        std::vector<int> too_long(128, ids[0]);
        HttpResult r = h.post_response({{"arcint", {{"v", 1}, {"input_ids", too_long}}}});
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.body["error"]["code"].get<std::string>(),
                 std::string("context_length_exceeded"));
    }

    // Valid input_ids served with exact prompt token count (no template wrapping!)
    {
        HttpResult r = h.post_response({{"arcint", {{"v", 1}, {"input_ids", ids}}}});
        CHECK_EQ(r.status, 200);
        CHECK_EQ(r.body["usage"]["input_tokens"].get<int>(), static_cast<int>(ids.size()));
    }

    // /tokenize also accepts arcint.input_ids and returns the exact ids & count
    {
        HttpResult tr = tokenize_request(
            h.ctx, json{{"arcint", {{"v", 1}, {"input_ids", ids}}}});
        CHECK_EQ(tr.status, 200);
        CHECK_EQ(tr.body["count"].get<int>(), static_cast<int>(ids.size()));
        CHECK_EQ(tr.body["tokens"].get<std::vector<int>>(), ids);
    }
}

// ------------------------------------------------------------ B3: snapshots + persistence
TEST(feyntalk_snapshots_pin_kv_restore_and_disk_reload) {
    namespace fs = std::filesystem;
    const fs::path tmp = make_temp_dir("arcint-feyntalk-snap");

    std::string pinned_rid;
    std::string pinned_snap_id;
    int         t1_input_tokens = 0;

    {
        ResponseStore::Limits lim;
        lim.entries = 2;
        lim.ttl_s   = 60;
        Harness h(4096, 1, lim);
        h.cfg.responses_dir = tmp.string();
        h.ctx.responses->set_persist_dir(tmp.string());

        // Turn 1
        HttpResult t1 = h.post_response(
            {{"input", "Remember project codename HYPERION."},
             {"arcint", {{"v", 1}, {"session", "sess-snap"}}}});
        CHECK_EQ(t1.status, 200);
        pinned_rid      = t1.body["id"].get<std::string>();
        t1_input_tokens = t1.body["usage"]["input_tokens"].get<int>();

        // Capture KV and pin snapshot
        auto stored = h.ctx.responses->find_stored_any(pinned_rid);
        CHECK(stored != nullptr);
        std::vector<int> expected = stored->prompt_ids;
        expected.insert(expected.end(), stored->output_ids.begin(), stored->output_ids.end());
        auto kv_buf = std::make_shared<std::vector<uint8_t>>();
        std::vector<int> captured_tokens;
        CHECK(h.backend->capture_slot_state(0, expected, *kv_buf, captured_tokens));
        CHECK(!kv_buf->empty());

        std::string err;
        auto info = h.ctx.responses->pin_snapshot(pinned_rid, kv_buf, captured_tokens, &err);
        CHECK(info.has_value());
        if (!info) return;
        pinned_snap_id = info->id;
        CHECK(info->kv_captured);
        CHECK(info->persisted);
        CHECK_EQ(info->session, std::string("sess-snap"));

        // Flood the store with 4 unpinned turns to force LRU eviction AND overwrite slot 0 KV
        for (int i = 0; i < 4; ++i) {
            HttpResult filler = h.post_response(
                {{"input", "Completely unrelated prompt number " + std::to_string(i)}});
            CHECK_EQ(filler.status, 200);
        }
        // TTL sweep far in the future must NOT drop the pinned snapshot
        h.ctx.responses->sweep(static_cast<int64_t>(std::time(nullptr)) + 100000);
        CHECK(h.ctx.responses->find_stored_any(pinned_rid) != nullptr);
        CHECK_EQ(h.ctx.responses->snapshot_count(), 1);

        // Continuing from the pinned snapshot restores its captured KV onto slot 0!
        HttpResult t2 = h.post_response(
            {{"previous_response_id", pinned_rid},
             {"input", "What was the codename?"}});
        CHECK_EQ(t2.status, 200);
        CHECK(t2.body["usage"]["input_tokens_details"]["cached_tokens"].get<int>() >=
              t1_input_tokens);
    }

    // Simulate a fresh process restart reading from the same --responses-dir!
    {
        Harness h2(4096, 1);
        h2.cfg.responses_dir = tmp.string();
        h2.ctx.responses->set_persist_dir(tmp.string());
        const int reloaded = h2.ctx.responses->load_persisted_snapshots();
        CHECK_EQ(reloaded, 1);

        auto snaps = h2.ctx.responses->list_snapshots();
        CHECK_EQ(snaps.size(), size_t(1));
        CHECK_EQ(snaps[0].response_id, pinned_rid);
        CHECK_EQ(snaps[0].id, pinned_snap_id);
        CHECK_EQ(snaps[0].session, std::string("sess-snap"));
        CHECK(snaps[0].kv_captured);
        CHECK(snaps[0].persisted);

        // Note: on the stub backend, tokenizer ids are interned lazily; warm the
        // reloaded prompt tokens or verify continuation renders & succeeds!
        HttpResult t3 = h2.post_response(
            {{"previous_response_id", pinned_rid},
             {"input", "Confirm codename after restart."}});
        CHECK_EQ(t3.status, 200);

        // Drop snapshot removes it from list and deletes disk files
        auto dropped = h2.ctx.responses->drop_snapshot(pinned_snap_id);
        CHECK(dropped.has_value());
        CHECK_EQ(h2.ctx.responses->snapshot_count(), 0);
        CHECK(!fs::exists(tmp / (pinned_rid + ".json")));
        CHECK(!fs::exists(tmp / (pinned_rid + ".kv")));
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST(feyntalk_http_snapshot_endpoints_end_to_end) {
    Config cfg;
    cfg.n_ctx    = 4096;
    cfg.parallel = 1;
    cfg.host     = "127.0.0.1";
    cfg.port     = 0;
    auto backend = make_stub_backend(4096, 0, "stub", {}, SamplerDefaults{}, 1, {}, &cfg);
    SlotPool slots(1);
    Context  ctx{.cfg = &cfg, .backend = backend.get(), .slots = &slots};
    ctx.responses = std::make_shared<ResponseStore>(ResponseStore::Limits{});

    // Bind on an ephemeral port by trying a small range
    HttpServer* srv_ptr = nullptr;
    std::unique_ptr<HttpServer> server;
    int port = 19840;
    // Test through direct ResponseStore + server HTTP via background thread
    cfg.port = port;
    server   = std::make_unique<HttpServer>(cfg, ctx);
    srv_ptr  = server.get();
    std::thread th([srv_ptr] { srv_ptr->listen(); });
    // Wait briefly for listener
    httplib::Client cli("127.0.0.1", port);
    for (int i = 0; i < 50; ++i) {
        if (cli.Get("/health")) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // 1. POST /v1/responses with session + priority
    auto r1 = cli.Post("/v1/responses",
                       json{{"input", "snapshot via http"},
                            {"arcint", {{"v", 1}, {"session", "http-s1"}, {"priority", "interactive"}}}}
                           .dump(),
                       "application/json");
    CHECK(r1 && r1->status == 200);
    if (!r1 || r1->status != 200) {
        server->stop();
        th.join();
        return;
    }
    const json j1  = json::parse(r1->body);
    const std::string rid = j1["id"].get<std::string>();

    // 2. POST /v1/responses/{id}/snapshot
    auto r_snap = cli.Post("/v1/responses/" + rid + "/snapshot", "{}", "application/json");
    CHECK(r_snap && r_snap->status == 200);
    const json jsnap = json::parse(r_snap->body);
    CHECK_EQ(jsnap["response_id"].get<std::string>(), rid);
    CHECK_EQ(jsnap["session"].get<std::string>(), std::string("http-s1"));
    CHECK(jsnap["kv_captured"].get<bool>());

    // 3. GET /v1/responses/snapshots
    auto r_list = cli.Get("/v1/responses/snapshots");
    CHECK(r_list && r_list->status == 200);
    const json jlist = json::parse(r_list->body);
    CHECK_EQ(jlist["data"].size(), size_t(1));
    CHECK_EQ(jlist["data"][0]["response_id"].get<std::string>(), rid);

    // 4. DELETE /v1/responses/{id}/snapshot
    auto r_del = cli.Delete("/v1/responses/" + rid + "/snapshot");
    CHECK(r_del && r_del->status == 200);
    const json jdel = json::parse(r_del->body);
    CHECK(jdel["deleted"].get<bool>());

    // 5. GET /v1/responses/snapshots now empty; second DELETE is 404
    auto r_list2 = cli.Get("/v1/responses/snapshots");
    CHECK(r_list2 && r_list2->status == 200);
    CHECK_EQ(json::parse(r_list2->body)["data"].size(), size_t(0));
    auto r_del2 = cli.Delete("/v1/responses/" + rid + "/snapshot");
    CHECK(r_del2 && r_del2->status == 404);

    server->stop();
    th.join();
}
