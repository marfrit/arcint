#include "http/server.h"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <httplib.h>
#ifdef ARCINT_TLS
#include <openssl/err.h>
#endif

#include "api/auth.h"
#include "api/error.h"
#include "api/metrics.h"
#include "api/renderer.h"
#include "api/request_id.h"
#include "api/responses.h"
#include "api/responses_state.h"
#include "api/responses_stream.h"
#include "api/slots.h"
#include "api/tokenize.h"
#include "util/log.h"

namespace lgc {
namespace {

using json = nlohmann::json;

constexpr size_t kMaxPayloadBytes = 64ull * 1024 * 1024;

void send_json(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(api::dump_json(body), "application/json");
}

// Parses the body into the caller's document type: the chat route keeps the
// keys in the order the client sent them (nlohmann::ordered_json, the tool
// specs' order reaches the template), the other routes read the sorted
// nlohmann::json their fields are.
template <typename Document>
bool read_json(const httplib::Request& req, httplib::Response& res, Document& out) {
    try {
        out = Document::parse(req.body);
    } catch (const json::exception& e) {
        send_json(res, 400,
                  api::invalid_request(log::format("request body is not valid JSON: %s",
                                                   e.what())));
        return false;
    }
    return true;
}

// The peer-liveness probe for a request: cpp-httplib's detail::is_socket_alive,
// a zero-timeout poll plus a MSG_PEEK, so it neither blocks nor writes a byte.
// It used to be the sink's is_writable, which is select_write under this
// server's 3600 s write timeout -- it could block under the backend's mutex --
// and without CPPHTTPLIB_USE_POLL it read EVERY fd >= 1024 as gone (this build
// defines poll for exactly that, see CMakeLists.txt). No socket (a direct
// call in a test): nothing is watched.
api::PeerProbe peer_probe(socket_t sock) {
    return [sock] {
        if (sock < 0) return true;
        return httplib::detail::is_socket_alive(sock);
    };
}

// X-Request-Id: resolved once per request, before routing, and carried on the
// response object from there - into the route lambda (which copies it into the
// prepared request struct) and into the logger. A value the client sent is kept
// only if it fits api::resolve_request_id's grammar; the bytes it sent are never
// logged, only the fact that they were replaced.
void apply_request_id(const httplib::Request& req, httplib::Response& res) {
    // Once per response. The expect-100 path resolves the id before routing and
    // routing's own pre-routing handler runs afterwards for the same response;
    // a second pass would mint a DIFFERENT id whenever the inbound value was
    // unusable, and would log the replacement twice.
    if (res.has_header(api::kRequestIdHeader)) return;
    const api::RequestId rid = api::resolve_request_id(req.get_header_value(api::kRequestIdHeader));
    res.set_header(api::kRequestIdHeader, rid.id);
    if (rid.replaced) {
        log::verbose("http",
                     "inbound X-Request-Id is not usable (1..128 of [A-Za-z0-9._:-] expected); "
                     "replaced by the generated id rid=%s",
                     rid.id.c_str());
    }
}

// One req: line per refusal at parse/prepare time (nothing answers it in the
// log today otherwise, and the live run had to reproduce a 400 by hand). The
// response bytes are unchanged; the numbers the envelope carries
// (prompt_tokens/n_ctx on an overflow) go on the line.
void log_refusal(const char* surface, const api::HttpResult& err, std::string_view rid) {
    const json& e = err.body["error"];
    const std::string code = (e.contains("code") && e["code"].is_string())
                                ? e["code"].get<std::string>() : "invalid_request";
    const std::string param = (e.contains("param") && e["param"].is_string())
                                ? e["param"].get<std::string>() : "";
    std::string numbers;
    if (err.body.contains("prompt_tokens") && err.body["prompt_tokens"].is_number_integer())
        numbers += log::format(" prompt_tokens=%d", err.body["prompt_tokens"].get<int>());
    if (err.body.contains("n_ctx") && err.body["n_ctx"].is_number_integer())
        numbers += log::format(" n_ctx=%d", err.body["n_ctx"].get<int>());
    log::warn("req", "%s refused: %d code=%s%s%s%s", surface, err.status, code.c_str(),
              param.empty() ? "" : log::format(" param=%s", param.c_str()).c_str(),
              numbers.c_str(), api::rid_suffix(rid).c_str());
}

// The in-flight registry entry's life: removed on every exit, including an
// exception out of the route (a leaked registry entry would answer a cancel
// with 200 for a response that is gone).
struct FlightGuard {
    FlightGuard(api::ResponseStore* s, std::string i) : store(s), id(std::move(i)) {}
    api::ResponseStore* store = nullptr;
    std::string         id;
    ~FlightGuard() {
        if (store != nullptr) store->end_in_flight(id);
    }
};

// The pre-auth exemptions, shared by the pre-routing handler and the
// Expect: 100-continue handler. /health is open for GET/HEAD probes only (a
// POST /health is not a probe and must not read its body unauthenticated),
// and an OPTIONS is a CORS preflight only when it carries
// Access-Control-Request-Method -- the header a browser adds; a bare OPTIONS
// is not exempt. Both are documented in the campaign/docs as intended.
bool auth_exempt(const httplib::Request& req) {
    if ((req.method == "GET" || req.method == "HEAD") && req.path == "/health") return true;
    if (req.method == "OPTIONS") {
        // A whitespace-only value is not a method and must not exempt: the
        // header is trimmed here rather than left to cpp-httplib's parser, so
        // the rule is arcint's own. A non-empty method may itself have
        // surrounding spaces (a client that padded the value).
        const std::string method = req.get_header_value("Access-Control-Request-Method");
        size_t            b = 0, e = method.size();
        while (b < e && (method[b] == ' ' || method[b] == '\t')) ++b;
        while (e > b && (method[e - 1] == ' ' || method[e - 1] == '\t')) --e;
        if (b < e) return true;
    }
    return false;
}

}  // namespace

struct HttpServer::Impl {
    const Config&   cfg;
    api::Context&   ctx;
    // A plain Server, or httplib's SSLServer in an ARCINT_TLS build with
    // --tls-cert/--tls-key. The base pointer is enough: routing and listen()
    // go through it, and process_and_close_socket() is virtual.
    std::unique_ptr<httplib::Server> svr;
    // The stop signal's flag: SIGTERM/SIGINT sets it through stop(), and every
    // request prepared while it is set carries it into the backend, which ends
    // at its next token or ubatch boundary (DESIGN §3.7). A stop is terminal:
    // nothing clears it for this process's life.
    std::atomic<bool> stopping{false};

    Impl(const Config& c, api::Context& x);

    void route();

    // --api-key/--api-key-file: the pre-routing handler calls this for every
    // request; no key configured is the identity. A refused request answers
    // the OpenAI-shaped 401 and never reaches the route or reads the body.
    bool authorized(const httplib::Request& req, httplib::Response& res) const;
};

HttpServer::Impl::Impl(const Config& c, api::Context& x) : cfg(c), ctx(x) {
#ifdef ARCINT_TLS
    if (!cfg.tls_cert.empty()) {
        svr = std::make_unique<httplib::SSLServer>(cfg.tls_cert.c_str(), cfg.tls_key.c_str());
        if (!svr->is_valid()) {
            // httplib frees its SSL_CTX when the certificate or key cannot be
            // loaded; is_valid() then says so, and the OpenSSL error queue
            // holds the reason. Without this the failure surfaced later as a
            // misleading "could not bind".
            char                reason[256] = {0};
            const unsigned long err        = ERR_get_error();
            if (err != 0) ERR_error_string_n(err, reason, sizeof reason);
            throw std::runtime_error(log::format(
                "could not enable TLS: --tls-cert/--tls-key could not be loaded%s%s",
                reason[0] != '\0' ? ": " : "", reason));
        }
    } else
#endif
        svr = std::make_unique<httplib::Server>();
    // Only after the point that can throw: a failed construction must not
    // leave the context pointing at this object's already-dead stop flag.
    ctx.stop_flag = &stopping;
}

bool HttpServer::Impl::authorized(const httplib::Request& req, httplib::Response& res) const {
    // No key: the surface is the one every build up to this one had.
    if (cfg.api_key_sha256.empty()) return true;
    if (api::bearer_matches(req.get_header_value("Authorization"), cfg.api_key_sha256)) return true;
    // RFC 6750 §3: a bearer-protected resource names its scheme.
    res.set_header("WWW-Authenticate", "Bearer");
    // The pre-routing refusal does not read the request body; ask the client to
    // close rather than leave those bytes in a connection it reuses.
    res.set_header("Connection", "close");
    send_json(res, 401, api::error_body(
        "invalid API key: this server requires an `Authorization: Bearer <key>` header",
        "invalid_request_error", "invalid_api_key"));
    return false;
}

bool tls_material_loads(const Config& cfg, std::string& error) {
    error.clear();
#ifdef ARCINT_TLS
    if (cfg.tls_cert.empty()) return true;
    // The same calls httplib's SSLServer constructor makes, without a server
    // and without binding; main runs this before the model load so a bad
    // certificate is a boot error, not a failure after minutes of loading.
    SSL_CTX* ctx = SSL_CTX_new(TLS_server_method());
    bool     ok  = ctx != nullptr;
    if (ok) {
        ok = SSL_CTX_use_certificate_chain_file(ctx, cfg.tls_cert.c_str()) == 1 &&
             SSL_CTX_use_PrivateKey_file(ctx, cfg.tls_key.c_str(), SSL_FILETYPE_PEM) == 1 &&
             SSL_CTX_check_private_key(ctx) == 1;
    }
    if (!ok) {
        char                reason[256] = {0};
        const unsigned long err        = ERR_get_error();
        if (err != 0) ERR_error_string_n(err, reason, sizeof reason);
        error = log::format("could not enable TLS: --tls-cert/--tls-key could not be loaded%s%s",
                            reason[0] != '\0' ? ": " : "", reason);
        if (ctx != nullptr) SSL_CTX_free(ctx);
        return false;
    }
    SSL_CTX_free(ctx);
    return true;
#else
    (void)cfg;
    return true;
#endif
}

void HttpServer::Impl::route() {
    // httplib's default on Linux is SO_REUSEPORT alone: a second server of the
    // same user would share the port and take part of its requests, and a
    // restart after a server that used SO_REUSEADDR could not bind for as long
    // as that server's connections sit in TIME_WAIT (up to 60 s).
    svr->set_socket_options([](socket_t sock) {
        const int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&on), sizeof on);
    });
    svr->set_payload_max_length(kMaxPayloadBytes);
    svr->set_read_timeout(60, 0);
    // Decode can run for minutes at long contexts; a short write timeout would
    // cut a healthy stream off mid-generation.
    svr->set_write_timeout(3600, 0);

    if (cfg.http_threads > 0) {
        const size_t n     = static_cast<size_t>(cfg.http_threads);
        svr->new_task_queue = [n] { return new httplib::ThreadPool(n); };
    }

    svr->set_logger([this](const httplib::Request& req, const httplib::Response& res) {
        // The id this request was answered with: the line a gateway log line is
        // matched against. Empty only on a response that never resolved one
        // (the post-routing backstop below normally covers that).
        const std::string rid = api::rid_suffix(res.get_header_value(api::kRequestIdHeader));
        log::verbose("http", "%s %s -> %d%s", req.method.c_str(), req.path.c_str(), res.status,
                     rid.c_str());
        // The request counter reads the status the route actually committed,
        // refusals included (--metrics only).
        if (ctx.metrics != nullptr)
            ctx.metrics->observe_request(api::metrics_route_label(req.path), res.status);
    });

    svr->set_exception_handler(
        [](const httplib::Request&, httplib::Response& res, std::exception_ptr ep) {
            std::string what = "unknown error";
            try {
                std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                what = e.what();
            } catch (...) {
            }
            log::error("http", "unhandled exception: %s", what.c_str());
            send_json(res, 500, api::error_body(what, "internal_error"));
        });

    svr->set_error_handler([](const httplib::Request& req, httplib::Response& res) {
        // httplib calls this for every status >= 400, a handler's own 404 (a
        // named lane's unknown model, §4.2) included: only a 404 without a
        // body is a missing route
        if (res.status == 404 && res.body.empty()) {
            send_json(res, 404,
                      api::error_body(log::format("no route for %s %s", req.method.c_str(),
                                                  req.path.c_str()),
                                      "invalid_request_error", "not_found"));
        }
    });

    // X-Request-Id, every request, with or without --api-key. httplib installs
    // exactly ONE pre-routing handler (set_pre_routing_handler assigns), and
    // Server::routing() calls it above the expect_content() block, so the id is
    // resolved before the body is read and before the auth check can answer a
    // 401 - the auth check therefore rides in this same handler.
    svr->set_pre_routing_handler(
        [this](const httplib::Request& req, httplib::Response& res) {
            apply_request_id(req, res);
            if (!cfg.api_key_sha256.empty() && !auth_exempt(req) && !authorized(req, res))
                return httplib::Server::HandlerResponse::Handled;
            return httplib::Server::HandlerResponse::Unhandled;
        });
    // A response written without ever routing - a 414 for an over-long request
    // URI is set in handle_request above the routing() call - still carries the
    // header: post_routing_handler_ runs in write_response_core before the
    // status line and headers go out, which is also what puts the id on an SSE
    // response before its first chunk.
    svr->set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.get_header_value(api::kRequestIdHeader).empty())
            res.set_header(api::kRequestIdHeader, api::new_request_id());
    });

    // --api-key: the check itself runs in the pre-routing handler above, before
    // the request body is read, so an unauthenticated POST up to the 64 MiB
    // payload cap is refused unread and an unknown path is a 401 rather than a
    // route probe. /health stays open for probes -- it reveals the served model
    // id, an intended trade-off -- and a CORS preflight cannot carry the key.
    if (!cfg.api_key_sha256.empty()) {
        // The permissive CORS a secured browser client needs to read the
        // responses it was allowed to send (401s included). X-Request-Id is both
        // allowed on the way in and exposed on the way out, or a browser client
        // could send an id but never read one back.
        svr->set_default_headers({{"Access-Control-Allow-Origin", "*"},
                                 {"Access-Control-Expose-Headers", api::kRequestIdHeader}});
        svr->Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
            res.status = 204;
            res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
            res.set_header("Access-Control-Allow-Headers",
                           std::string("Authorization, Content-Type, ") + api::kRequestIdHeader);
            res.set_header("Access-Control-Max-Age", "86400");
        });
        // httplib writes 100 Continue above routing, so an unauthenticated
        // request with Expect: 100-continue would be answered 100 before the
        // pre-routing 401. Answer the 401 here instead; httplib then closes
        // the connection (the default arm) without reading the body.
        svr->set_expect_100_continue_handler(
            [this](const httplib::Request& req, httplib::Response& res) -> int {
                // Above routing() as well, so this is where the id has to be
                // resolved when this handler is the one answering the 401: the
                // pre-routing handler never sees the request. Resolved here, it
                // is the same id the rest of the response would have carried.
                apply_request_id(req, res);
                if (auth_exempt(req)) return 100;
                if (!authorized(req, res)) return 401;
                return 100;
            });
    }

    svr->Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, api::health(ctx));
    });

    svr->Get("/props", [this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, api::props(ctx));
    });

    // GET /metrics (--metrics): the Prometheus text format over what arcint
    // already computes. Off by default: without the flag the route does not
    // exist and the default surface is unchanged.
    if (ctx.cfg != nullptr && ctx.cfg->metrics) {
        svr->Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
            res.status = 200;
            res.set_content(ctx.metrics != nullptr ? ctx.metrics->render(ctx) : std::string(),
                            "text/plain; version=0.0.4; charset=utf-8");
        });
    }

    // GET /slots (--slots): what each slot is doing right now, as state only.
    // Off by default, and behind --api-key like every other route (the
    // pre-routing handler answers the 401 before routing). The document names
    // no prompt, completion, token id or sampling parameter — api/slots.h says
    // why that is the whole contract, and slots.sh proves the marker stays out.
    if (ctx.cfg != nullptr && ctx.cfg->slots) {
        svr->Get("/slots", [this](const httplib::Request&, httplib::Response& res) {
            send_json(res, 200, api::slots_json(ctx));
        });
    }

    svr->Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, api::models(ctx));
    });

    // ops item 3: the llama-server-compatible token surface. Behind the same
    // key as every other route; `/tokenize` also takes a chat or Responses
    // body and counts it through the request's own prepare path. POST only,
    // like llama-server.
    svr->Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
        json body;
        if (!read_json(req, res, body)) return;
        const api::HttpResult r = api::tokenize_request(ctx, body);
        send_json(res, r.status, r.body);
    });
    svr->Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
        json body;
        if (!read_json(req, res, body)) return;
        const api::HttpResult r = api::detokenize_request(ctx, body);
        send_json(res, r.status, r.body);
    });

    // feyntalk W6a (docs/campaigns/feyntalk.md, D4): the renderer material the
    // gateway consumes. Behind the same key as /props when --api-key is set; a
    // unit without material answers
    // 404 `renderer_not_served` (the stub, --tts), never an empty bundle.
    // The body is the backend's cached serialization, served by reference; a
    // 4xx is the serialized error envelope (W6a review finding 3).
    svr->Get("/v1/responses/renderer", [this](const httplib::Request&, httplib::Response& res) {
        const api::RendererBundle r = api::renderer_bundle(ctx);
        res.status = r.status;
        res.set_content(r.status == 200 && r.body != nullptr ? *r.body : r.error,
                        "application/json");
    });

    // The TTS surface (docs/milestone-1.2.0.md D4/D5). Both routes refuse from
    // prepare_speech with a clear message when the build has no --tts or no
    // audio-generation mmproj; the voice list is a names-only probe.
    svr->Get("/v1/audio/voices", [this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, api::voices(ctx));
    });

    svr->Post("/v1/audio/speech", [this](const httplib::Request& req, httplib::Response& res) {
        json body;
        if (!read_json(req, res, body)) return;

        auto prep = std::make_shared<api::PreparedSpeech>();
        // The id resolved in the pre-routing handler, off the response it is
        // answered with: from here every log line of this request names it.
        prep->request_id = res.get_header_value(api::kRequestIdHeader);
        if (auto err = api::prepare_speech(ctx, body, *prep)) {
            send_json(res, err->status, err->body);
            return;
        }

        // Same lane machinery as the chat routes: admission is a status code
        // before any byte of the answer is committed.
        auto lease = std::make_shared<api::SlotPool::Lease>();
        int  slot  = -1;
        if (auto err = api::acquire_slot(ctx, prep->lane, *lease, slot, -1, prep->request_id)) {
            send_json(res, err->status, err->body);
            return;
        }

        const api::SpeechResult r = api::run_speech(ctx, *prep, slot);
        if (r.status != 200 || r.wav.empty()) {
            send_json(res, r.status, r.error);
            return;
        }
        res.status = 200;
        res.set_content(r.wav, "audio/wav");
    });

    svr->Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::ordered_json body;
        if (!read_json(req, res, body)) return;

        auto prep = std::make_shared<api::PreparedChat>();
        // The id resolved in the pre-routing handler, off the response it is
        // answered with: from here every log line of this request names it. Set
        // before prepare_*, which fills the struct's other fields.
        prep->request_id = res.get_header_value(api::kRequestIdHeader);
        if (auto err = api::prepare_chat(ctx, body, *prep)) {
            send_json(res, err->status, err->body);
            return;
        }

        // The lane is taken here, before a single response byte is committed —
        // a 503 has to be a status code, and once the SSE body has started it
        // can only be a message inside a 200. Named lanes: the lane prepare
        // resolved from the model field, and only that one.
        auto lease = std::make_shared<api::SlotPool::Lease>();
        int  slot  = -1;
        if (auto err = api::acquire_slot(ctx, prep->lane, *lease, slot, -1, prep->request_id)) {
            send_json(res, err->status, err->body);
            return;
        }

        if (!prep->req.stream) {
            // The probe rides the prepared input, so the backend runs it as it
            // is: a stream:false client that leaves during a long prefill is
            // seen at the next boundary too. A stop signal answers a 503; a
            // gone client's response is not built (r.gone).
            prep->input.peer_alive = peer_probe(req.socket);
            const api::HttpResult r = api::run_chat(ctx, *prep, slot);
            if (r.gone) return;
            send_json(res, r.status, r.body);
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        // The lease rides in the provider so the lane is held for exactly as
        // long as the stream lives, and freed when it ends however it ends.
        const socket_t sock = req.socket;
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, prep, lease, slot, sock](size_t, httplib::DataSink& sink) {
                // The handlers turn a generation's exceptions into an error
                // event; this is the last guard: nothing thrown here may leave
                // httplib's worker thread, which would end the process.
                try {
                    prep->input.peer_alive = peer_probe(sock);
                    api::stream_chat(ctx, *prep, slot, [&sink](std::string_view data) {
                        return sink.write(data.data(), data.size());
                    });
                } catch (const std::exception& e) {
                    log::error("http", "stream ended by an exception: %s", e.what());
                } catch (...) {
                    log::error("http", "%s", "stream ended by an unknown exception");
                }
                sink.done();
                // httplib reads `false` as Error::Canceled and tears the
                // connection down; the stream ended normally, so say so and let
                // keep-alive survive.
                return true;
            });
    });



    // GET /v1/responses/snapshots: list active/persisted snapshots.
    svr->Get("/v1/responses/snapshots", [this](const httplib::Request&, httplib::Response& res) {
        if (!ctx.responses) {
            send_json(res, 200, json{{"object", "list"}, {"data", json::array()}});
            return;
        }
        json data = json::array();
        for (const api::SnapshotInfo& info : ctx.responses->list_snapshots())
            data.push_back(api::snapshot_info_json(info));
        send_json(res, 200, json{{"object", "list"}, {"data", std::move(data)}});
    });

    // POST /v1/responses/{id}/snapshot: pin (and optionally capture KV + persist)
    // a stored response so LRU/TTL eviction will not drop it.
    svr->Post(R"(/v1/responses/([^/]+)/snapshot)", [this](const httplib::Request& req,
                                                          httplib::Response& res) {
        const std::string id = req.matches[1];
        if (!ctx.responses) {
            send_json(res, 404, api::responses_error(
                "no snapshot route without a response store: this process keeps none",
                "not_found", "response_not_found"));
            return;
        }
        bool capture_kv = true;
        if (!req.body.empty()) {
            json body;
            try {
                body = json::parse(req.body);
            } catch (const json::exception& e) {
                send_json(res, 400, api::responses_error(
                    log::format("request body is not valid JSON: %s", e.what()),
                    "invalid_request", "invalid_request"));
                return;
            }
            if (!body.is_object()) {
                send_json(res, 400, api::responses_error(
                    "snapshot request body must be a JSON object",
                    "invalid_request", "invalid_request"));
                return;
            }
            if (body.contains("capture_kv")) {
                if (!body["capture_kv"].is_boolean()) {
                    send_json(res, 400, api::responses_error(
                        "capture_kv must be a boolean",
                        "invalid_request", "invalid_request", "capture_kv"));
                    return;
                }
                capture_kv = body["capture_kv"].get<bool>();
            }
        }
        auto stored = ctx.responses->find_stored_any(id);
        if (!stored) {
            send_json(res, 404, api::responses_error(
                "no stored response with this id", "not_found", "response_not_found"));
            return;
        }

        std::shared_ptr<const std::vector<uint8_t>> kv_blob;
        std::vector<int>                            kv_tokens;
        if (capture_kv && ctx.backend && stored->slot >= 0 && !stored->prompt_ids.empty()) {
            std::vector<int> expected = stored->prompt_ids;
            if (stored->output_ids_complete) {
                expected.insert(expected.end(), stored->output_ids.begin(), stored->output_ids.end());
            }
            auto buf = std::make_shared<std::vector<uint8_t>>();
            std::vector<int> captured_tokens;
            if (ctx.backend->capture_slot_state(stored->slot, expected, *buf, captured_tokens) &&
                !buf->empty()) {
                kv_blob   = std::move(buf);
                kv_tokens = std::move(captured_tokens);
            }
        }

        std::string persist_err;
        auto info = ctx.responses->pin_snapshot(id, std::move(kv_blob), std::move(kv_tokens),
                                                &persist_err);
        if (!info) {
            send_json(res, 404, api::responses_error(
                "no stored response with this id", "not_found", "response_not_found"));
            return;
        }
        if (!persist_err.empty()) {
            log::warn("req", "snapshot %s pinned in memory but disk persist failed: %s",
                      id.c_str(), persist_err.c_str());
        }
        send_json(res, 200, api::snapshot_info_json(*info));
    });

    // DELETE /v1/responses/{id}/snapshot: drop a pinned snapshot (and any disk files).
    svr->Delete(R"(/v1/responses/([^/]+)/snapshot)", [this](const httplib::Request& req,
                                                            httplib::Response& res) {
        const std::string id = req.matches[1];
        if (!ctx.responses) {
            send_json(res, 404, api::responses_error(
                "no snapshot route without a response store: this process keeps none",
                "not_found", "snapshot_not_found"));
            return;
        }
        auto dropped = ctx.responses->drop_snapshot(id);
        if (!dropped) {
            send_json(res, 404, api::responses_error(
                "no pinned snapshot with this id", "not_found", "snapshot_not_found"));
            return;
        }
        send_json(res, 200, json{{"id", dropped->id},
                                 {"response_id", dropped->response_id},
                                 {"deleted", true}});
    });

    // POST /v1/responses/{id}/cancel (docs/campaigns/feyntalk.md Cancel, W4; an
    // arcint extension — the spec defines no cancel endpoint or state). An
    // in-flight response: set the flag and answer the in-progress snapshot with
    // arcint.cancelling. A stored terminal response is 409; an unknown id 404.
    svr->Post(R"(/v1/responses/([^/]+)/cancel)", [this](const httplib::Request& req,
                                                      httplib::Response& res) {
        const std::string id = req.matches[1];
        if (!ctx.responses) {
            send_json(res, 404, api::responses_error(
                "no cancel route without a response store: this process keeps none",
                "not_found", "response_not_found"));
            return;
        }
        if (auto inflight = ctx.responses->find_in_flight(id)) {
            inflight->cancel->store(true, std::memory_order_relaxed);
            api::ResponseParts parts;
            parts.status    = "in_progress";
            parts.output    = json::array();
            parts.usage     = nullptr;
            parts.completed = false;
            json body = api::response_resource(inflight->prep->req, inflight->prep->chat, parts);
            body["arcint"] = {{"v", 1}, {"cancelling", true}};
            send_json(res, 200, body);
            return;
        }
        if (ctx.responses->find_stored_any(id)) {
            send_json(res, 409, api::responses_error(
                "this response has already ended; a terminal response cannot be cancelled",
                "invalid_request", "response_not_cancellable"));
            return;
        }
        send_json(res, 404, api::responses_error(
            "no in-flight or stored response with this id", "not_found", "response_not_found"));
    });

    // Open Responses (docs/campaigns/feyntalk.md W1): one request path, one
    // generation path. parse_response_request maps the body onto a ChatRequest,
    // prepare_response hands it to the chat route's own prepare_from_chat, and
    // run_response drives it exactly as run_chat does. Non-stream only in W1:
    // stream:true is refused by the parser with the spec's envelope.
    svr->Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::exception& e) {
            const api::HttpResult err{400, api::responses_error(
                log::format("request body is not valid JSON: %s", e.what()),
                "invalid_request", "invalid_request")};
            log_refusal("responses", err, res.get_header_value(api::kRequestIdHeader));
            send_json(res, err.status, err.body);
            return;
        }

        api::ResponseRequest parsed;
        if (auto err = api::parse_response_request(body, parsed)) {
            log_refusal("responses", *err, res.get_header_value(api::kRequestIdHeader));
            send_json(res, err->status, err->body);
            return;
        }

        auto prep = std::make_shared<api::PreparedResponse>();
        // The chat half of the struct carries the request id (PreparedResponse
        // embeds PreparedChat), so the responses path logs the same id.
        prep->chat.request_id = res.get_header_value(api::kRequestIdHeader);
        if (auto err = api::prepare_response(ctx, std::move(parsed), *prep)) {
            log_refusal("responses", *err, res.get_header_value(api::kRequestIdHeader));
            send_json(res, err->status, err->body);
            return;
        }

        auto lease = std::make_shared<api::SlotPool::Lease>();
        int  slot  = -1;
        if (auto err = api::acquire_slot(ctx, prep->chat.lane, *lease, slot, prep->affinity_slot,
                                         prep->chat.request_id, prep->background_priority)) {
            // The spec maps a busy service to 429 too_many_requests; the chat
            // route keeps its 503. The refusal's slots/lanes diagnostics ride
            // into the 429 body (review F1).
            const api::HttpResult busy = api::responses_busy(*err);
            send_json(res, busy.status, busy.body);
            return;
        }

        // The cancel flag and the registry entry exist BEFORE the first event:
        // `response.created` is what gives the client the id it cancels by. The
        // flag is ORed into the peer closure, so every boundary check the engine
        // already makes sees a cancel exactly as it sees a close.
        std::shared_ptr<std::atomic<bool>> cancel;
        std::shared_ptr<FlightGuard>       flight;
        if (ctx.responses) {
            cancel = std::make_shared<std::atomic<bool>>(false);
            auto entry = std::make_shared<api::InFlightResponse>();
            entry->id     = prep->chat.id;
            entry->lane   = prep->chat.lane;
            entry->cancel = cancel;
            entry->prep   = prep;
            ctx.responses->begin_in_flight(std::move(entry));
            flight = std::make_shared<FlightGuard>(ctx.responses.get(), prep->chat.id);
        }
        const socket_t sock = req.socket;
        auto peer = [sock, cancel] {
            if (cancel && cancel->load(std::memory_order_relaxed)) return false;
            return peer_probe(sock)();
        };

        if (!prep->req.chat.stream) {
            prep->chat.input.cancel     = cancel;
            prep->chat.input.peer_alive = peer;
            const api::HttpResult r = api::run_response(ctx, *prep, slot);
            if (r.gone) return;
            send_json(res, r.status, r.body);
            return;
        }

        // SSE (docs/campaigns/feyntalk.md W2): the writer emits one event per
        // frame, `event:` equal to the body's type, and a terminal event before
        // [DONE]. The lease rides in the provider so the lane is held for exactly
        // as long as the stream lives.
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, prep, lease, slot, sock, cancel, flight, peer](size_t, httplib::DataSink& sink) {
                try {
                    prep->chat.input.cancel     = cancel;
                    prep->chat.input.peer_alive = peer;
                    api::stream_response(ctx, *prep, slot, [&sink](std::string_view data) {
                        return sink.write(data.data(), data.size());
                    });
                } catch (const std::exception& e) {
                    log::error("http", "responses stream ended by an exception: %s", e.what());
                } catch (...) {
                    log::error("http", "%s", "responses stream ended by an unknown exception");
                }
                sink.done();
                return true;
            });
    });

    svr->Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        json body;
        if (!read_json(req, res, body)) return;

        auto prep = std::make_shared<api::PreparedCompletion>();
        prep->request_id = res.get_header_value(api::kRequestIdHeader);
        if (auto err = api::prepare_completion(ctx, body, *prep)) {
            send_json(res, err->status, err->body);
            return;
        }

        auto lease = std::make_shared<api::SlotPool::Lease>();
        int  slot  = -1;
        if (auto err = api::acquire_slot(ctx, prep->lane, *lease, slot, -1, prep->request_id)) {
            send_json(res, err->status, err->body);
            return;
        }

        if (!prep->req.stream) {
            prep->input.peer_alive = peer_probe(req.socket);
            const api::HttpResult r = api::run_completion(ctx, *prep, slot);
            if (r.gone) return;
            send_json(res, r.status, r.body);
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        const socket_t sock = req.socket;
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, prep, lease, slot, sock](size_t, httplib::DataSink& sink) {
                // The handlers turn a generation's exceptions into an error
                // event; this is the last guard: nothing thrown here may leave
                // httplib's worker thread, which would end the process.
                try {
                    prep->input.peer_alive = peer_probe(sock);
                    api::stream_completion(ctx, *prep, slot, [&sink](std::string_view data) {
                        return sink.write(data.data(), data.size());
                    });
                } catch (const std::exception& e) {
                    log::error("http", "stream ended by an exception: %s", e.what());
                } catch (...) {
                    log::error("http", "%s", "stream ended by an unknown exception");
                }
                sink.done();
                return true;
            });
    });

    // The embeddings surface (docs/embedding-service.md): POST /v1/embeddings in
    // the OpenAI shape and POST /embeddings in llama.cpp's own. Both refuse from
    // prepare_embeddings when the process was not started with --embedding, with
    // llama.cpp server's own string. The lane machinery is the speech route's:
    // admission is a status code before any byte of the answer is committed.
    auto embeddings_route = [this](bool oai) {
        return [this, oai](const httplib::Request& req, httplib::Response& res) {
            json body;
            if (!read_json(req, res, body)) return;

            auto prep = std::make_shared<api::PreparedEmbeddings>();
            // The id resolved in the pre-routing handler, off the response it is
            // answered with: from here every log line of this request names it.
            prep->request_id = res.get_header_value(api::kRequestIdHeader);
            if (auto err = api::prepare_embeddings(ctx, body, oai, *prep)) {
                log_refusal("embeddings", *err, prep->request_id);
                send_json(res, err->status, err->body);
                return;
            }

            auto lease = std::make_shared<api::SlotPool::Lease>();
            int  slot  = -1;
            if (auto err = api::acquire_slot(ctx, prep->lane, *lease, slot, -1, prep->request_id)) {
                send_json(res, err->status, err->body);
                return;
            }

            // An embeddings answer is one JSON document, never a stream: the
            // whole batch is decoded before the first byte is written.
            const api::HttpResult r = api::run_embeddings(ctx, *prep, slot);
            send_json(res, r.status, r.body);
        };
    };
    svr->Post("/v1/embeddings", embeddings_route(/*oai=*/true));
    svr->Post("/embeddings", embeddings_route(/*oai=*/false));
}

HttpServer::HttpServer(const Config& cfg, api::Context& ctx)
    : impl_(std::make_unique<Impl>(cfg, ctx)) {
    impl_->route();
}

HttpServer::~HttpServer() = default;

bool HttpServer::listen() {
    return impl_->svr->listen(impl_->cfg.host.c_str(), impl_->cfg.port);
}

void HttpServer::stop() {
    // The running requests first, then the listener: a generation that writes
    // nothing (a long prefill, a buffered tool call) would otherwise outlive
    // the stop signal, and a stop during one timed out and was killed.
    impl_->stopping.store(true, std::memory_order_relaxed);
    impl_->svr->stop();
}

}  // namespace lgc
