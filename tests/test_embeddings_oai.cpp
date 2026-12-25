// The embeddings surface (docs/embedding-service.md): POST /v1/embeddings in
// the OpenAI shape and POST /embeddings in llama.cpp's own, driven through
// api::prepare_embeddings / api::run_embeddings against the stub backend.
//
// What is asserted here is the CONTRACT, which is llama.cpp server's: the item
// keys, the response object, the summed usage, the base64 arm's bit-identity
// with the float arm, and the refusal strings -- each of those is a port of a
// named upstream function, and the test names the case it covers.
//
// Device-free by construction: the stub's vectors are a hash of the input's
// token ids, so the shapes, the norms and the refusals are testable on any
// host. What the stub cannot show is the decode itself -- that a pooled row is
// read off the sequence, that an input longer than the micro-batch is chunked
// for pooling `last` and refused for `mean`/`cls`, and that the vectors agree
// with llama.cpp server's on one GGUF. Those need a card and a model; a green
// run here is not evidence about them.
#include "api/handlers.h"

#include "exec/backend.h"
#include "harness.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace lgc;
using nlohmann::json;

namespace {

// A started unit: the stub with the embeddings mode the flags describe, the
// Config the handlers read their defaults from, and one pool of one slot --
// the shape a unit without named lanes has (Context::lanes empty, so the
// `model` field is not binding and the served name is the answer's).
struct Env {
    Config                   cfg;
    std::unique_ptr<Backend> backend;
    api::SlotPool            slots{1};
    api::Context             ctx;

    explicit Env(bool embedding = true, const std::string& pooling = "last", int normalize = 2,
                 const std::string& served = "embed-model") {
        cfg.stub              = true;
        cfg.embedding         = embedding;
        cfg.pooling           = pooling;
        cfg.embd_normalize    = normalize;
        cfg.served_model_name = served;
        backend = make_stub_backend(4096, 0, served, {}, {}, 1, {}, &cfg);
        ctx.cfg     = &cfg;
        ctx.backend = backend.get();
        ctx.slots   = &slots;
    }

    // The named-lane surface (DESIGN.md §4.2): one lane of its own pool, which
    // the request's `model` field picks by name.
    void one_named_lane(const std::string& name) {
        lane_pool = std::make_unique<api::SlotPool>(1);
        ctx.lanes.push_back(api::Lane{.name = name, .n_ctx = 4096, .seq = 1, .pool = lane_pool.get()});
    }

    std::unique_ptr<api::SlotPool> lane_pool;
};

// One request through the route's own two steps, as server.cpp calls them.
api::HttpResult post(Env& env, const json& body, bool oai = true) {
    api::PreparedEmbeddings prep;
    if (auto err = api::prepare_embeddings(env.ctx, body, oai, prep)) return *err;
    return api::run_embeddings(env.ctx, prep, /*slot=*/0);
}

std::vector<float> vector_at(const json& body, size_t i) {
    return body.at("data").at(i).at("embedding").get<std::vector<float>>();
}

double l2(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(s);
}

// The test's own base64 decoder: the answer's bytes are compared against the
// float arm's, so a decoder that shares the encoder's bug would hide it.
std::string b64_decode(const std::string& in) {
    static const std::string kAlphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int  acc = 0, bits = 0;
    for (char c : in) {
        if (c == '=') break;
        const size_t v = kAlphabet.find(c);
        if (v == std::string::npos) continue;
        acc = (acc << 6) | static_cast<int>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xff));
        }
    }
    return out;
}

std::vector<float> floats_of(const std::string& bytes) {
    std::vector<float> v(bytes.size() / sizeof(float));
    std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
    return v;
}

json keys_of(const json& o) {
    json k = json::array();
    for (auto it = o.begin(); it != o.end(); ++it) k.push_back(it.key());
    return k;
}

}  // namespace

// (a) one string in, one item out: the OpenAI list object, the item's exact
// keys, and the request's model echoed back (upstream's
// format_embeddings_response_oaicompat: `model` is the request's field when it
// has one).
TEST(embeddings_oai_string_input_shape) {
    Env env;
    const api::HttpResult r = post(env, {{"model", "embed-model"}, {"input", "hello world"}});
    CHECK_EQ(r.status, 200);
    CHECK_EQ(keys_of(r.body), json::array({"data", "model", "object", "usage"}));
    CHECK_EQ(r.body["object"].get<std::string>(), "list");
    CHECK_EQ(r.body["model"].get<std::string>(), "embed-model");
    CHECK_EQ(r.body["data"].size(), 1u);
    CHECK_EQ(keys_of(r.body["data"][0]), json::array({"embedding", "index", "object"}));
    CHECK_EQ(r.body["data"][0]["object"].get<std::string>(), "embedding");
    CHECK_EQ(r.body["data"][0]["index"].get<int>(), 0);
    CHECK_EQ(r.body["data"][0]["embedding"].size(),
             static_cast<size_t>(env.backend->status().n_embd));
    // the token count of the one input, counted with the same tokenizer the
    // route used (the stub's splitter, not a real BPE)
    const int want = static_cast<int>(env.backend->tokenizer().encode("hello world", true).size());
    CHECK_EQ(r.body["usage"]["prompt_tokens"].get<int>(), want);
    CHECK_EQ(r.body["usage"]["total_tokens"].get<int>(), want);
}

// The model field is not binding on a unit with one name: whatever a client
// sends, the answer carries the served name (the house rule of the generation
// routes; llama.cpp server echoes the request's own field instead --
// docs/embedding-service.md records the difference).
TEST(embeddings_model_field_answers_the_served_name) {
    Env env;
    CHECK_EQ(post(env, {{"model", "whatever-the-client-says"}, {"input", "x"}}).body["model"]
                 .get<std::string>(),
             "embed-model");
    CHECK_EQ(post(env, {{"input", "x"}}).body["model"].get<std::string>(), "embed-model");
}

// With named lanes the field does bind: it picks the lane, the answer carries
// the lane's name, and a name this unit does not serve is the 404 that lists
// the lanes (resolve_lane, the same as on the generation routes).
TEST(embeddings_named_lanes_pick_and_name) {
    Env env;
    env.one_named_lane("coder");
    const api::HttpResult named = post(env, {{"model", "coder"}, {"input", "x"}});
    CHECK_EQ(named.status, 200);
    CHECK_EQ(named.body["model"].get<std::string>(), "coder");

    const api::HttpResult unknown = post(env, {{"model", "nobody"}, {"input", "x"}});
    CHECK_EQ(unknown.status, 404);
    CHECK(unknown.body["error"]["message"].get<std::string>().find("coder") != std::string::npos);
}

// (b) an array of inputs: one item each, in the request's order, with the
// indexes 0..n-1 and usage.prompt_tokens the SUM of the per-input counts.
TEST(embeddings_oai_array_input_sums_usage) {
    Env env;
    const std::vector<std::string> inputs{"arcint embedding gate probe", "a second row", "drei"};
    json in = json::array();
    int  want = 0;
    for (const std::string& s : inputs) {
        in.push_back(s);
        want += static_cast<int>(env.backend->tokenizer().encode(s, true).size());
    }
    const api::HttpResult r = post(env, {{"input", in}});
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body["data"].size(), 3u);
    for (int i = 0; i < 3; ++i) CHECK_EQ(r.body["data"][i]["index"].get<int>(), i);
    CHECK_EQ(r.body["usage"]["prompt_tokens"].get<int>(), want);
    CHECK_EQ(r.body["usage"]["total_tokens"].get<int>(), want);
    // one input's vector does not depend on its neighbours: the same string
    // alone and in the batch is the same vector
    const api::HttpResult one = post(env, {{"input", inputs[0]}});
    CHECK_EQ(vector_at(one.body, 0), vector_at(r.body, 0));
}

// (c) encoding_format: the base64 arm carries its own encoding_format and
// decodes to dim*4 bytes of little-endian float32, bit-identical to the float
// arm's numbers (upstream encodes the raw buffer as it sits in memory).
TEST(embeddings_oai_base64_is_bit_identical_to_float) {
    Env env;
    const json req{{"input", "bit identity probe"}};
    json float_req = req;
    float_req["encoding_format"] = "float";
    json b64_req = req;
    b64_req["encoding_format"] = "base64";

    const api::HttpResult f = post(env, float_req);
    const api::HttpResult b = post(env, b64_req);
    CHECK_EQ(f.status, 200);
    CHECK_EQ(b.status, 200);
    CHECK(!f.body["data"][0].contains("encoding_format"));
    CHECK_EQ(b.body["data"][0]["encoding_format"].get<std::string>(), "base64");

    const std::string encoded = b.body["data"][0]["embedding"].get<std::string>();
    const std::string bytes   = b64_decode(encoded);
    const size_t      dim     = static_cast<size_t>(env.backend->status().n_embd);
    CHECK_EQ(bytes.size(), dim * sizeof(float));
    CHECK_EQ(floats_of(bytes), vector_at(f.body, 0));
}

// (d) a format that is neither float nor base64 is refused with upstream's
// string; so is a value that is not a string at all (llama.cpp server lets the
// type error become a 500, arcint answers the same 400 -- the deviation is
// recorded in docs/embedding-service.md).
TEST(embeddings_oai_encoding_format_refusals) {
    Env env;
    for (const json& bad : {json("int8"), json("float16"), json(8), json(nullptr), json(8.5),
                            json(json::array({"float"})), json(false)}) {
        const api::HttpResult r = post(env, {{"input", "x"}, {"encoding_format", bad}});
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.body["error"]["message"].get<std::string>(),
                 "The format to return the embeddings in. Can be either float or base64");
        CHECK_EQ(r.body["error"]["param"].get<std::string>(), "encoding_format");
    }
}

// OpenAI's `dimensions` shortens the served vector. This route serves the width
// the artifact has and truncates nothing, so a width it does not have is
// refused by name rather than answered with a 200 and a vector of another size
// -- the rule this tree applies to a field that would change the result. The
// served width itself is a no-op and is accepted. A JSON null is the field
// ABSENT (what a typed client sends for "not set"), and a value that is not an
// integer is a type error with its own text.
TEST(embeddings_dimensions_is_refused_by_name) {
    Env env;
    const int n_embd = env.backend->status().n_embd;
    CHECK(n_embd > 0);

    const api::HttpResult shorter = post(env, {{"input", "x"}, {"dimensions", n_embd - 1}});
    CHECK_EQ(shorter.status, 400);
    CHECK(shorter.body["error"]["message"].get<std::string>().find("dimensions") != std::string::npos);
    CHECK_EQ(shorter.body["error"]["param"].get<std::string>(), "dimensions");

    const api::HttpResult longer = post(env, {{"input", "x"}, {"dimensions", n_embd + 7}});
    CHECK_EQ(longer.status, 400);
    CHECK_EQ(longer.body["error"]["param"].get<std::string>(), "dimensions");

    // not an integer: its own text, naming the field and the served width
    for (const json& bad : {json("eight"), json(8.5), json(true), json(json::array({8}))}) {
        const api::HttpResult typed = post(env, {{"input", "x"}, {"dimensions", bad}});
        CHECK_EQ(typed.status, 400);
        CHECK_EQ(typed.body["error"]["param"].get<std::string>(), "dimensions");
        CHECK(typed.body["error"]["message"].get<std::string>().find("must be an integer") !=
              std::string::npos);
    }

    // null is absent: the answer is the full width, as if the field was not sent
    const api::HttpResult null_dim = post(env, {{"input", "x"}, {"dimensions", nullptr}});
    CHECK_EQ(null_dim.status, 200);
    CHECK_EQ(vector_at(null_dim.body, 0), vector_at(post(env, {{"input", "x"}}).body, 0));

    const api::HttpResult served = post(env, {{"input", "x"}, {"dimensions", n_embd}});
    CHECK_EQ(served.status, 200);
    CHECK_EQ(vector_at(served.body, 0).size(), static_cast<size_t>(n_embd));
}

// (e) neither field: upstream's string, and `content` alone downgrades the
// answer to llama.cpp's own shape (a bare array of {index, embedding}).
TEST(embeddings_oai_input_or_content_required) {
    Env env;
    const api::HttpResult none = post(env, {{"model", "embed-model"}});
    CHECK_EQ(none.status, 400);
    CHECK_EQ(none.body["error"]["message"].get<std::string>(),
             "\"input\" or \"content\" must be provided");

    const api::HttpResult content = post(env, {{"content", "the non-OAI field"}});
    CHECK_EQ(content.status, 200);
    CHECK(content.body.is_array());
    CHECK_EQ(content.body.size(), 1u);
    CHECK_EQ(keys_of(content.body[0]), json::array({"embedding", "index"}));
}

// POST /embeddings is llama.cpp's own route: the bare array, with the rows the
// pooling produced (one vector for a pooled context).
TEST(embeddings_non_oai_route_shape) {
    Env env;
    const api::HttpResult r = post(env, {{"input", {"one", "two"}}}, /*oai=*/false);
    CHECK_EQ(r.status, 200);
    CHECK(r.body.is_array());
    CHECK_EQ(r.body.size(), 2u);
    CHECK_EQ(r.body[0]["index"].get<int>(), 0);
    CHECK_EQ(r.body[1]["index"].get<int>(), 1);
    CHECK_EQ(r.body[0]["embedding"].size(), 1u);
    CHECK_EQ(r.body[0]["embedding"][0].size(),
             static_cast<size_t>(env.backend->status().n_embd));
}

// (f) an empty array and an empty string are both refused, with the two
// different strings upstream uses for them.
TEST(embeddings_oai_empty_input_refusals) {
    Env env;
    const api::HttpResult arr = post(env, {{"input", json::array()}});
    CHECK_EQ(arr.status, 400);
    CHECK_EQ(arr.body["error"]["message"].get<std::string>(), "\"input\" must not be empty");

    const api::HttpResult str = post(env, {{"input", ""}});
    CHECK_EQ(str.status, 400);
    CHECK_EQ(str.body["error"]["message"].get<std::string>(), "Input content cannot be empty");
}

// (g) a process started without --embedding refuses with upstream's string, on
// both routes, before it looks at the body. 501 is llama.cpp server's own
// status for ERROR_TYPE_NOT_SUPPORTED.
TEST(embeddings_refused_without_the_mode) {
    Env env(/*embedding=*/false);
    for (const bool oai : {true, false}) {
        const api::HttpResult r = post(env, {{"input", "x"}}, oai);
        CHECK_EQ(r.status, 501);
        CHECK_EQ(r.body["error"]["message"].get<std::string>(),
                 "This server does not support embeddings. Start it with `--embeddings`");
        CHECK_EQ(r.body["error"]["type"].get<std::string>(), "not_supported_error");
    }
}

// (h) pooling none is not OpenAI-compatible: the OAI route refuses with
// upstream's string, while llama.cpp's own route serves the per-token rows.
TEST(embeddings_oai_refuses_pooling_none) {
    Env env(true, "none");
    const api::HttpResult oai = post(env, {{"input", "one two three"}});
    CHECK_EQ(oai.status, 400);
    CHECK_EQ(oai.body["error"]["message"].get<std::string>(),
             "Pooling type 'none' is not OAI compatible. Please use a different pooling type");

    const api::HttpResult own = post(env, {{"input", "one two three"}}, /*oai=*/false);
    CHECK_EQ(own.status, 200);
    const size_t tokens = env.backend->tokenizer().encode("one two three", true).size();
    CHECK_EQ(own.body[0]["embedding"].size(), tokens);
}

// A unit started without --pooling publishes the pooling its metadata carries,
// and the OAI route refuses `none`. What this case can see is the stub's own
// fallback (no pooling word means `none` there); that a real artifact's metadata
// decides it is the load-time decision the llama backend makes, and it is not
// this case's.
TEST(embeddings_default_pooling_is_the_artifacts) {
    Env env(true, /*pooling=*/"");
    CHECK_EQ(env.backend->status().pooling, "none");
    CHECK_EQ(post(env, {{"input", "x"}}).status, 400);
}

// (i) the norm: --embd-normalize 2 answers a unit vector, -1 the raw one, and a
// request's own embd_normalize overrides the unit's for that call.
TEST(embeddings_norm_is_applied) {
    Env l2_env(true, "last", /*normalize=*/2);
    const api::HttpResult normed = post(l2_env, {{"input", "normalise me"}});
    CHECK_EQ(normed.status, 200);
    CHECK_NEAR(l2(vector_at(normed.body, 0)), 1.0, 1e-6);

    Env raw_env(true, "last", /*normalize=*/-1);
    const api::HttpResult raw = post(raw_env, {{"input", "normalise me"}});
    CHECK(std::abs(l2(vector_at(raw.body, 0)) - 1.0) > 1e-3);

    // the per-request override (llama.cpp server's extension to the OAI shape)
    const api::HttpResult off = post(l2_env, {{"input", "normalise me"}, {"embd_normalize", -1}});
    CHECK_EQ(off.status, 200);
    CHECK_EQ(vector_at(off.body, 0), vector_at(raw.body, 0));
    const api::HttpResult bad = post(l2_env, {{"input", "x"}, {"embd_normalize", "two"}});
    CHECK_EQ(bad.status, 400);
    CHECK_EQ(bad.body["error"]["param"].get<std::string>(), "embd_normalize");
    // -1 is the floor: common_embd_normalize takes -1 as "no norm" and every
    // n >= 0 as a p-norm, so a lower value would reach the p-norm with a
    // negative exponent
    for (const json& low : {json(-2), json(-9), json(-1.5), json(-1000000000000LL)}) {
        const api::HttpResult r = post(l2_env, {{"input", "x"}, {"embd_normalize", low}});
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.body["error"]["param"].get<std::string>(), "embd_normalize");
    }
    // and a number past a 32-bit int is refused, not wrapped
    const api::HttpResult huge =
        post(l2_env, {{"input", "x"}, {"embd_normalize", 9223372036854775807LL}});
    CHECK_EQ(huge.status, 400);
    CHECK_EQ(huge.body["error"]["param"].get<std::string>(), "embd_normalize");
    // the other p-norms are served
    CHECK_EQ(post(l2_env, {{"input", "x"}, {"embd_normalize", 0}}).status, 200);
    CHECK_EQ(post(l2_env, {{"input", "x"}, {"embd_normalize", 5}}).status, 200);
}

// The vector is the input's: different inputs, different vectors; the same
// input twice, the same vector. Without a model there is no semantics to
// assert, only that the surface carries what the backend produced.
TEST(embeddings_vectors_follow_the_input) {
    Env env;
    const api::HttpResult a  = post(env, {{"input", "the same text"}});
    const api::HttpResult a2 = post(env, {{"input", "the same text"}});
    const api::HttpResult b  = post(env, {{"input", "another text"}});
    CHECK_EQ(vector_at(a.body, 0), vector_at(a2.body, 0));
    CHECK(vector_at(a.body, 0) != vector_at(b.body, 0));
}

// (j) the width is published: /v1/models and /props carry n_embd and the
// pooling, and the answered vector has that width.
TEST(embeddings_publish_n_embd_and_pooling) {
    Env env;
    const json models = api::models(env.ctx);
    CHECK_EQ(models["data"][0]["n_embd"].get<int>(), env.backend->status().n_embd);
    CHECK_EQ(models["data"][0]["pooling"].get<std::string>(), "last");

    const json props = api::props(env.ctx);
    CHECK_EQ(props["model"]["n_embd"].get<int>(), env.backend->status().n_embd);
    CHECK_EQ(props["model"]["pooling"].get<std::string>(), "last");
    CHECK_EQ(props["embedding"]["enabled"].get<bool>(), true);
    CHECK_EQ(props["embedding"]["normalize"].get<int>(), 2);

    const api::HttpResult r = post(env, {{"input", "x"}});
    CHECK_EQ(vector_at(r.body, 0).size(), static_cast<size_t>(props["model"]["n_embd"].get<int>()));

    // a unit that serves no embeddings publishes the mode it serves
    Env plain(/*embedding=*/false);
    const json p2 = api::props(plain.ctx);
    CHECK_EQ(p2["embedding"]["enabled"].get<bool>(), false);
    CHECK(p2["model"]["pooling"].is_null());
}

// (k) an input given as token ids: an array with an integer in it is ONE input
// of ids, not a list of inputs (upstream's json_is_array_and_contains_numbers),
// and a mixed array of ids and strings is concatenated as upstream's
// tokenize_mixed does.
TEST(embeddings_token_id_input) {
    Env env;
    Tokenizer& tok = env.backend->tokenizer();
    const std::vector<int> ids = tok.encode("token ids in", true);
    CHECK(!ids.empty());

    const api::HttpResult by_id = post(env, {{"input", ids}});
    CHECK_EQ(by_id.status, 200);
    CHECK_EQ(by_id.body["data"].size(), 1u);   // one input, not one per id
    CHECK_EQ(by_id.body["usage"]["prompt_tokens"].get<int>(), static_cast<int>(ids.size()));
    CHECK_EQ(vector_at(by_id.body, 0), vector_at(post(env, {{"input", "token ids in"}}).body, 0));

    // an id list and a mixed list are the same input shape, both read as ids
    const api::HttpResult mixed =
        post(env, {{"input", json::array({ids[0], "and text", ids.back()})}});
    CHECK_EQ(mixed.status, 200);
    CHECK_EQ(mixed.body["data"].size(), 1u);
}

// An id the vocabulary does not hold is the client's 400, naming `input`:
// llama.cpp server reads the number into an int (a 64-bit value into 32 bits)
// and decodes whatever it got, which reaches the model as some other token -- a
// vector for an input the client did not send. Negative ids, ids at and past
// the vocabulary's size, and values that do not fit a 32-bit int are refused,
// in a plain id list and in a mixed list alike.
TEST(embeddings_token_id_out_of_range) {
    Env env;
    Tokenizer& tok = env.backend->tokenizer();
    const std::vector<int> ids = tok.encode("in range", true);
    CHECK(!ids.empty());
    const int n_vocab = tok.vocab_size();
    CHECK(n_vocab > 0);

    const std::vector<json> bad_ids{json(-1),
                                    json(n_vocab),
                                    json(n_vocab + 4096),
                                    json(std::numeric_limits<int>::max()),
                                    json(1LL << 40),
                                    json(std::numeric_limits<long long>::max()),
                                    json(std::numeric_limits<unsigned long long>::max())};
    for (const json& bad : bad_ids) {
        const api::HttpResult r = post(env, {{"input", json::array({ids[0], bad})}});
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.body["error"]["param"].get<std::string>(), "input");
        // the mixed form (an id among strings) is checked by the same rule
        const api::HttpResult m = post(env, {{"input", json::array({ids[0], "text", bad})}});
        CHECK_EQ(m.status, 400);
        CHECK_EQ(m.body["error"]["param"].get<std::string>(), "input");
    }

    // the highest id the vocabulary holds is served
    const api::HttpResult top = post(env, {{"input", json::array({n_vocab - 1})}});
    CHECK_EQ(top.status, 200);
}


// An input shape the route cannot read is refused, naming what it does take.
TEST(embeddings_input_shape_refusals) {
    Env env;
    // a bare number, and an array of objects: neither is one of the four shapes
    const api::HttpResult number = post(env, {{"input", 42}});
    CHECK_EQ(number.status, 400);
    CHECK(number.body["error"]["message"].get<std::string>().find("must be a string") !=
          std::string::npos);

    const api::HttpResult nested = post(env, {{"input", json::array({json::array({json::object()})})}});
    CHECK_EQ(nested.status, 400);

    // an object with a content list: its text parts are concatenated, and a
    // media part needs the projector, which this route does not run, so it is
    // refused rather than embedded as the text around it
    const json text_parts = json{{"content", json::array(
        {json{{"type", "text"}, {"text", "one "}}, json{{"type", "text"}, {"text", "two"}}})}};
    const api::HttpResult text = post(env, {{"input", text_parts}});
    CHECK_EQ(text.status, 200);
    CHECK_EQ(vector_at(text.body, 0), vector_at(post(env, {{"input", "one two"}}).body, 0));

    // every non-text part: an image, audio, video, or a type this route does not
    // know -- refused naming the projector, with `input` at fault, rather than
    // embedded as the text around a part it dropped
    for (const char* type : {"image_url", "input_audio", "video", "file"}) {
        const json part = json{{"content", json::array({json{{"type", type}, {"text", "ignored"}}})}};
        const api::HttpResult r = post(env, {{"input", part}});
        CHECK_EQ(r.status, 400);
        CHECK_EQ(r.body["error"]["param"].get<std::string>(), "input");
        CHECK(r.body["error"]["message"].get<std::string>().find("projector") != std::string::npos);
        CHECK(r.body["error"]["message"].get<std::string>().find(type) != std::string::npos);
    }
    // a content list of parts that are not objects is a shape error, not an id
    // list: a number in there is never read as a token
    const api::HttpResult numeric_part = post(env, {{"input", json{{"content", json::array({5})}}}});
    CHECK_EQ(numeric_part.status, 400);
    CHECK_EQ(numeric_part.body["error"]["param"].get<std::string>(), "input");
}

// (l) an input longer than the micro-batch. On the stub there is no
// micro-batch to exceed, so what is proven here is the surface's half: a long
// input is one item, its token count is the usage, and its vector has the
// published width. The decode's half -- chunking for pooling `last`, the
// refusal for `mean`/`cls` and for a non-causal model, the 400 it answers --
// lives in the llama backend and is the card leg's.
TEST(embeddings_long_input_one_item) {
    Env env;
    std::string text;
    size_t tokens = 0;
    for (int i = 0; tokens <= 2048; ++i) {
        text += "word" + std::to_string(i % 97) + " ";
        tokens = env.backend->tokenizer().encode(text, true).size();
    }
    CHECK(tokens > 2048u);
    CHECK(tokens < 4096u);

    const api::HttpResult r = post(env, {{"input", json::array({text, "short"})}});
    CHECK_EQ(r.status, 200);
    if (r.status != 200) return;
    CHECK_EQ(r.body["data"].size(), 2u);
    CHECK_EQ(r.body["usage"]["prompt_tokens"].get<int>(),
             static_cast<int>(tokens) +
                 static_cast<int>(env.backend->tokenizer().encode("short", true).size()));
    CHECK_EQ(vector_at(r.body, 0).size(), static_cast<size_t>(env.backend->status().n_embd));
}

// An input over the lane is the client's 400 carrying the numbers (the backend
// throws ContextOverflowError; the answer is the embeddings route's own body,
// whose field is `input` -- the chat route's "compact the history" text would
// be advice about a history this request has none of).
TEST(embeddings_input_over_the_lane_is_a_400) {
    Env env;   // the stub's lane: 4096 tokens
    std::string text;
    for (int i = 0; i < 4200; ++i) text += "word" + std::to_string(i % 97) + " ";
    const int n_tok = static_cast<int>(env.backend->tokenizer().encode(text, true).size());
    CHECK(n_tok > 4096);

    const api::HttpResult r = post(env, {{"input", text}});
    CHECK_EQ(r.status, 400);
    CHECK_EQ(r.body["error"]["code"].get<std::string>(), "context_length_exceeded");
    CHECK_EQ(r.body["error"]["param"].get<std::string>(), "input");
    CHECK_EQ(r.body["error"]["prompt_tokens"].get<int>(), n_tok);
    CHECK_EQ(r.body["error"]["n_ctx"].get<int>(), 4096);
    CHECK_EQ(r.body["error"]["overflow"].get<int>(), n_tok - 4096);
    // and it is not a 500: the input, not the server
    CHECK(r.body["error"]["type"].get<std::string>() == "invalid_request_error");
}

// An embedding request leaves the lane as the language path expects to find
// it: no cells and no recorded tokens. The stub keeps the cells its own loop
// implies (Backend::kv_positions, the field GET /slots reads), which is what a
// chat after an embedding request would inherit: without the clear, the next
// prefill decodes at position 0 onto occupied cells (exec/backend_llama.cpp,
// the LaneGuard in embed()).
TEST(embeddings_leave_the_lane_empty) {
    Env env;
    auto chat = [&env] {
        GenerationInput gen;
        gen.prompt             = "a prompt";
        gen.sampler.max_tokens = 4;
        GenerationStats stats;
        env.backend->generate(gen, 0,
                              [](std::string_view, int) { return Control::Continue; }, stats);
    };

    chat();
    CHECK_EQ(env.backend->kv_positions().size(), 1u);
    CHECK(env.backend->kv_positions()[0] > 0);   // the chat left its cells, as the engine does

    // the refusal path first: an input over the lane is the client's 400, and
    // the lane the chat left cells in is empty again afterwards
    std::string big;
    for (int i = 0; i < 4200; ++i) big += "word" + std::to_string(i % 97) + " ";
    CHECK_EQ(post(env, {{"input", big}}).status, 400);
    CHECK_EQ(env.backend->kv_positions()[0], 0);

    // and the ordinary path
    chat();
    CHECK(env.backend->kv_positions()[0] > 0);
    const api::HttpResult r = post(env, {{"input", "hello world"}});
    CHECK_EQ(r.status, 200);
    CHECK_EQ(env.backend->kv_positions().size(), 1u);
    CHECK_EQ(env.backend->kv_positions()[0], 0);   // nothing for the next request to inherit
}

// (m) the routes are on /props' endpoint list, whether or not the unit serves
// them: a route that refuses is still a route this build has.
TEST(embeddings_routes_are_listed_on_props) {
    Env env;
    const json endpoints = api::props(env.ctx)["endpoints"];
    CHECK(std::find(endpoints.begin(), endpoints.end(), json("/v1/embeddings")) != endpoints.end());
    CHECK(std::find(endpoints.begin(), endpoints.end(), json("/embeddings")) != endpoints.end());

    Env plain(/*embedding=*/false);
    const json off = api::props(plain.ctx)["endpoints"];
    CHECK(std::find(off.begin(), off.end(), json("/v1/embeddings")) != off.end());
}

// A batch is admitted as one request: the pool is taken once for the whole
// batch, so a unit whose single slot is busy refuses it with the 503 the other
// routes answer, and the refusal carries the counts (DESIGN.md §4.1).
TEST(embeddings_take_one_slot_for_the_batch) {
    Env env;
    api::SlotPool::Lease held = env.slots.acquire_for(0.0);
    CHECK(held.index() >= 0);
    api::PreparedEmbeddings prep;
    CHECK(!api::prepare_embeddings(env.ctx, {{"input", json::array({"a", "b", "c"})}}, true, prep));
    api::SlotPool::Lease second;
    int                  slot = -1;
    const auto err = api::acquire_slot(env.ctx, prep.lane, second, slot);
    CHECK(err.has_value());
    CHECK_EQ(err->status, 503);
    CHECK(err->body.contains("error"));
}
