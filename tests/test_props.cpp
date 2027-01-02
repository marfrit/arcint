#include "api/handlers.h"

#include "harness.h"

#include <algorithm>
#include <fstream>
#include <sstream>

// /props (DESIGN.md §4, the served-configuration contract): every value in it
// must describe what THIS server is actually running, never a Config default
// the load path never looked at. A stub-only round trip (tests/roundtrip.sh)
// can prove the "nothing loaded" corner, but not the served one -- there is no
// card in the unit ladder to load a real model on. This file drives
// api::props() directly with a synthetic ModelStatus standing in for what the
// llama backend's load path sets.
namespace {

using namespace lgc;
using lgc::api::Context;
using lgc::api::SlotPool;

// A Tokenizer that is never called: props() never touches ctx.backend->
// tokenizer(), but Backend::tokenizer() is pure virtual and a FakeBackend
// still has to return *something* referenceable.
class UnusedTokenizer final : public Tokenizer {
public:
    std::vector<int> encode(std::string_view) override { return {}; }
    std::string      decode(const std::vector<int>&) override { return {}; }
    std::string      decode_one(int) override { return {}; }
    int              eos_id() const override { return 0; }
};

class FakeBackend final : public Backend {
public:
    ModelStatus st;

    const ModelStatus& status() const override { return st; }
    Tokenizer&          tokenizer() override { return tok_; }
    std::string         slot_loan_state() const override { return loan_state; }
    std::string         loan_state = "off";
    std::vector<std::pair<std::string, uint64_t>> downgrades() const override { return down; }
    std::vector<std::pair<std::string, uint64_t>> down;
    std::string          render_chat(const ChatRequest&) const override { return {}; }
    // Never called: props() only reads status() and template_caps().
    FinishReason generate(const GenerationInput&, int, const TokenCallback&,
                          GenerationStats&) override {
        return FinishReason::Stop;
    }

private:
    UnusedTokenizer tok_;
};

}  // namespace

TEST(props_cache_kv_dtype_reports_the_configured_llama_kv) {
    // The llama backend publishes llama_kv_dtype(cfg) as the KV precision it
    // serves: whatever --llama-kv says, not a fixed "f16" (which is what it
    // reported until 0.8.0 on units that ran q8_0:q4_0).
    struct Case { const char* k; const char* v; const char* want; };
    for (const Case& c : {Case{"f16", "f16", "f16"}, Case{"q8_0", "q8_0", "q8_0"},
                          Case{"q8_0", "q4_0", "q8_0:q4_0"}}) {
        Config cfg;
        cfg.llama_kv_k = c.k;
        cfg.llama_kv_v = c.v;

        FakeBackend backend;
        backend.st.id           = "model.gguf";
        backend.st.served_id    = backend.st.id;
        backend.st.loaded       = true;
        backend.st.kv_precision = llama_kv_dtype(cfg);

        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};

        const nlohmann::json j = lgc::api::props(ctx);
        CHECK_EQ(j.at("cache").at("kv_dtype").get<std::string>(), std::string(c.want));
    }
}

// The llama backend needs a card to construct, so what it publishes as the KV
// precision cannot be driven here; this is the tripwire for the exact defect
// (a literal "f16" there, whatever --llama-kv said): the backend must take the
// value from llama_kv_dtype(cfg), the function the cell above pins.
TEST(llama_backend_publishes_the_configured_kv_type) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("status_.kv_precision  = llama_kv_dtype(cfg);") != std::string::npos);
    CHECK(src.find("kv_precision  = \"") == std::string::npos);
}

// The coder template reads `preserve_thinking`: the capability field is the
// llama backend's (only the GGUF template knows), so this one fact stays a
// source scan. The construction itself (typed switches + passthrough, reserved
// keys refused) is test_chat.cpp's pure template_context case.
TEST(llama_backend_publishes_supports_preserve_thinking) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("supports_preserve_thinking") != std::string::npos);
    CHECK(src.find("supports_preserve_reasoning") != std::string::npos);   // kept
    // the levels the template takes, from the same scan the render maps with
    CHECK(src.find("\"reasoning_effort_levels\", template_reasoning_effort_levels(template_src_)") !=
          std::string::npos);
    // the closed set the route maps a level into, or refuses with (Qwen4's guard)
    CHECK(src.find("\"reasoning_effort_set\", template_reasoning_effort_set(template_src_)") != std::string::npos);
}

// The wire from render_chat to the shared construction: only a scan can see it
// device-free, and the scanned text is code, not a comment. Whitespace is
// stripped from both sides, so a formatting pass cannot break it.
TEST(llama_backend_render_chat_uses_the_template_context) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    std::string nows;
    for (char c : ss.str())
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nows += c;
    // The render hands the template's own source over: the reasoning_effort
    // level is mapped to the set that template accepts.
    CHECK(nows.find("extra=template_context(req,ctx_error,template_src_)") != std::string::npos);
    CHECK(nows.find("inputs.extra_context=extra") != std::string::npos);
}

TEST(props_reports_the_downgrades) {
    // The sweep reads this: an array, empty when none occurred, a key and a count each.
    FakeBackend backend;
    Config     cfg;
    SlotPool   slots(1);
    Context    ctx{&cfg, &backend, &slots};
    const auto none = lgc::api::props(ctx).at("downgrades");
    CHECK(none.is_array());
    CHECK_EQ(none.size(), size_t{0});
    backend.down = {{"src=opencl op=MUL_MAT type=q8_0 k=512 cols=1-4 path=generic reason=no-fast-path", 7}};
    const auto one = lgc::api::props(ctx).at("downgrades");
    CHECK_EQ(one.size(), size_t{1});
    CHECK_EQ(one[0].at("key").get<std::string>(), backend.down[0].first);
    CHECK_EQ(one[0].at("count").get<uint64_t>(), uint64_t{7});
}

TEST(parse_downgrades_takes_whole_lines_only) {
    const auto got = lgc::parse_downgrades("src=opencl a=1\t3\nno tab here\n\t5\nsrc=opencl b=2\tx\nsrc=opencl c=3\t4\ntruncated\t9");
    CHECK_EQ(got.size(), size_t{2});
    CHECK_EQ(got[0].first, std::string("src=opencl a=1"));
    CHECK_EQ(got[0].second, uint64_t{3});
    CHECK_EQ(got[1].first, std::string("src=opencl c=3"));
    CHECK_EQ(got[1].second, uint64_t{4});
    CHECK_EQ(lgc::parse_downgrades("").size(), size_t{0});
}

TEST(props_reports_the_slot_loan_state) {
    // /props names the loan's state ("off" by default, "armed"/"out"/"poisoned"/
    // "broken" from llama_context_slot_loan_state) so a request refused with
    // "the slot loan's state is ..." is explained without a log tail.
    FakeBackend backend;
    Config     cfg;
    SlotPool   slots(1);
    Context    ctx{&cfg, &backend, &slots};
    CHECK_EQ(lgc::api::props(ctx).at("slot_loan").at("state").get<std::string>(), std::string("off"));
    backend.loan_state = "armed";
    CHECK_EQ(lgc::api::props(ctx).at("slot_loan").at("state").get<std::string>(), std::string("armed"));
    backend.loan_state = "out";
    CHECK_EQ(lgc::api::props(ctx).at("slot_loan").at("state").get<std::string>(), std::string("out"));
}

// T11 (DESIGN.md §3.7): /props names the --tool-call-cut the server runs
TEST(props_reports_the_tool_call_cut) {
    FakeBackend backend;
    Config      cfg;
    SlotPool    slots(1);
    Context     ctx{&cfg, &backend, &slots};
    CHECK_EQ(lgc::api::props(ctx).value("tool_call_cut", std::string("absent")), std::string("item"));
    cfg.tool_call_cut = "text";
    CHECK_EQ(lgc::api::props(ctx).value("tool_call_cut", std::string("absent")), std::string("text"));
}

TEST(props_reports_the_served_file_and_what_the_backend_knows) {
    Config cfg;
    cfg.llama_mtp = 3;

    FakeBackend backend;
    backend.st.id            = "Qwen3.8-27B-Q4_K_M.gguf";
    backend.st.served_id     = "qwen3.8-agent";
    backend.st.quant         = "Q4_K - Medium";
    backend.st.arch          = "qwen35";
    backend.st.loaded        = true;
    backend.st.n_ctx         = 245760;
    backend.st.n_ctx_train   = 262144;
    backend.st.n_layer       = 64;
    backend.st.weights_bytes = 16'000'000'000ull;
    backend.st.mtp_enabled   = true;
    backend.st.kv_precision  = "q8_0:q4_0";

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};

    const nlohmann::json  j = lgc::api::props(ctx);
    const nlohmann::json& m = j.at("model");
    CHECK_EQ(m.at("id").get<std::string>(), std::string("qwen3.8-agent"));
    CHECK_EQ(m.at("canonical_id").get<std::string>(), std::string("Qwen3.8-27B-Q4_K_M.gguf"));
    CHECK_EQ(m.at("quant").get<std::string>(), std::string("Q4_K - Medium"));
    CHECK_EQ(m.at("architecture").get<std::string>(), std::string("qwen35"));
    CHECK_EQ(m.at("n_ctx").get<int>(), 245760);
    CHECK_EQ(m.at("n_ctx_train").get<int>(), 262144);
    CHECK_EQ(m.at("n_layer").get<int>(), 64);
    CHECK_EQ(j.at("mtp").at("requested").get<std::string>(), std::string("on"));
    CHECK(j.at("mtp").at("enabled").get<bool>());
    CHECK_EQ(j.at("cache").at("kv_dtype").get<std::string>(), std::string("q8_0:q4_0"));
}

// The endpoint list must name the token routes too: a discovering client reads
// it to know what this process serves.
TEST(props_endpoints_lists_the_token_routes) {
    Config      cfg;
    FakeBackend backend;
    backend.st.id        = "stub";
    backend.st.served_id = "stub";
    backend.st.loaded    = true;
    backend.st.stub      = true;
    backend.st.n_ctx     = 4096;
    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};

    const nlohmann::json j         = lgc::api::props(ctx);
    const nlohmann::json& endpoints = j.at("endpoints");
    auto has = [&](const char* path) {
        return std::find(endpoints.begin(), endpoints.end(), path) != endpoints.end();
    };
    CHECK(has("/tokenize"));
    CHECK(has("/detokenize"));
    CHECK(!has("/metrics"));   // --metrics off
    CHECK(!has("/slots"));     // --slots off

    // The two opt-in routes are named only once the operator asks for them:
    // the list says what this process serves, not what it could serve.
    cfg.metrics = true;
    cfg.slots   = true;
    // A value, not a reference: props() returns a temporary, and .at() into it
    // would leave this dangling.
    const nlohmann::json on = lgc::api::props(ctx).at("endpoints");
    auto serves = [&](const char* path) {
        return std::find(on.begin(), on.end(), path) != on.end();
    };
    CHECK(serves("/metrics"));
    CHECK(serves("/slots"));
}

// The projector's own halves: /props must report libmtmd's vision/audio caps,
// so a client tells the image path from the audio-generation path without
// reading the process's flags. A VLM mmproj carries vision, a TTS mmproj
// audio; the stub is false/false.
TEST(props_reports_the_projectors_own_halves) {
    struct Case { bool vis; bool aud; };
    for (const Case& c : {Case{true, false}, Case{false, true}, Case{false, false}}) {
        FakeBackend backend;
        backend.st.id            = "backbone.gguf";
        backend.st.served_id     = backend.st.id;
        backend.st.loaded        = true;
        backend.st.mmproj_loaded = c.vis || c.aud;
        backend.st.mmproj_vision = c.vis;
        backend.st.mmproj_audio  = c.aud;

        Config   cfg;
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};

        const nlohmann::json j = lgc::api::props(ctx);
        CHECK_EQ(j.at("multimodal").at("backbone_loaded").get<bool>(), true);
        CHECK_EQ(j.at("multimodal").at("mmproj_loaded").get<bool>(), c.vis || c.aud);
        CHECK_EQ(j.at("multimodal").at("vision").get<bool>(), c.vis);
        CHECK_EQ(j.at("multimodal").at("audio").get<bool>(), c.aud);
    }
}

// The values come from libmtmd's own cap query, not from --tts or an
// architecture name: the load site must call `mtmd_get_cap_from_file`.
TEST(llama_backend_publishes_the_projectors_own_caps) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("status_.mmproj_vision = mcap.inp_vision;") != std::string::npos);
    CHECK(src.find("status_.mmproj_audio  = mcap.inp_audio;") != std::string::npos);
}

// A Dory model: /props names the loop count and the recurrent KV mode that SERVE with where each came
// from (a flag or the file), and the physical and executed layer counts; null for any other model.
TEST(props_reports_the_dory_loops_and_kv_mode) {
    {
        Config cfg;
        cfg.llama_dory_loops = 2;
        FakeBackend backend;
        backend.st.loaded       = true;
        backend.st.arch         = "dory";
        backend.st.n_layer      = 72;
        backend.st.dory_present = true;
        backend.st.dory.loops           = 2;
        backend.st.dory.kv_mode         = "last_loop";
        backend.st.dory.loops_source    = "flag";
        backend.st.dory.kv_source       = "gguf";
        backend.st.dory.physical_layers = 72;
        backend.st.dory.executed_layers = 112;
        backend.st.dory.kv_layers       = 36;
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto& d = j.at("dory");
        CHECK_EQ(d.at("loops").get<int>(), 2);
        CHECK_EQ(d.at("loops_source").get<std::string>(), std::string("flag"));
        CHECK_EQ(d.at("recurrent_kv").get<std::string>(), std::string("last_loop"));
        CHECK_EQ(d.at("recurrent_kv_source").get<std::string>(), std::string("gguf"));
        CHECK_EQ(d.at("physical_layers").get<int>(), 72);
        CHECK_EQ(d.at("executed_layers").get<int>(), 112);
        CHECK_EQ(d.at("kv_cache_layers").get<int>(), 36);
        CHECK_EQ(j.at("model").at("n_layer").get<int>(), 72);   // the weights' count, not the executed one
    }
    {
        Config cfg;
        FakeBackend backend;   // any other model
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        CHECK(lgc::api::props(ctx).at("dory").is_null());
    }
}

// Nanbeige 4.3 3B (contrib/llama.cpp 0618): the loops the file declares, the physical blocks,
// the KV layers they imply (block_count * loops, one slot per execution layer) and the norm flag
// the graph runs - and null for every other model.
TEST(props_reports_the_nanbeige_loops_and_kv) {
    {
        Config cfg;
        FakeBackend backend;
        backend.st.loaded                = true;
        backend.st.arch                  = "nanbeige";
        backend.st.n_layer               = 22;   // the physical blocks, as the weights count
        backend.st.nanbeige_present      = true;
        backend.st.nanbeige_loops        = 2;
        backend.st.nanbeige_block_count  = 22;
        backend.st.nanbeige_kv_layers    = 44;
        backend.st.nanbeige_skip_norm    = false;
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&   nb = j.at("nanbeige");
        CHECK_EQ(nb.at("loops").get<int>(), 2);
        CHECK_EQ(nb.at("physical_blocks").get<int>(), 22);
        CHECK_EQ(nb.at("kv_cache_layers").get<int>(), 44);
        CHECK_EQ(nb.at("skip_loop_final_norm").get<bool>(), false);
        CHECK_EQ(j.at("model").at("n_layer").get<int>(), 22);   // the weights' count, not the executed one
    }
    {
        Config cfg;
        FakeBackend backend;   // any other model
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        CHECK(lgc::api::props(ctx).at("nanbeige").is_null());
    }
}

// Neutrino-2 (arch 'inkling2_loop' with fv51=true, contrib/llama.cpp 0616/0617): the fv51 flag,
// the loop geometry the file declares, the KV (execution) layers they imply (the prelude and coda
// once, the core once per pass - 48 for the bundled file, core/neutrino2.h), the sliding-window /
// full-attention split of those layers, the window the SWA layers keep and the model's default
// thinking budget - and null for every other model.
TEST(props_reports_the_neutrino2_geometry_and_budget) {
    {
        Config cfg;
        FakeBackend backend;
        backend.st.loaded                 = true;
        backend.st.arch                   = "inkling2_loop";
        backend.st.n_layer                = 24;   // the physical blocks, as the weights count
        backend.st.neutrino2_present      = true;
        backend.st.neutrino2_block_count  = 24;
        backend.st.neutrino2_loop_start   = 6;
        backend.st.neutrino2_loop_end     = 18;
        backend.st.neutrino2_loop_passes  = 3;
        backend.st.neutrino2_kv_layers    = 48;
        backend.st.neutrino2_swa_layers   = 40;
        backend.st.neutrino2_full_layers  = 8;
        backend.st.neutrino2_swa_window   = 1024;
        backend.st.neutrino2_think_budget = 4096;
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&   n2 = j.at("neutrino2");
        CHECK_EQ(n2.at("fv51").get<bool>(), true);
        CHECK_EQ(n2.at("block_count").get<int>(), 24);
        CHECK_EQ(n2.at("loop_start").get<int>(), 6);
        CHECK_EQ(n2.at("loop_end").get<int>(), 18);
        CHECK_EQ(n2.at("loop_passes").get<int>(), 3);
        CHECK_EQ(n2.at("kv_cache_layers").get<int>(), 48);
        CHECK_EQ(n2.at("swa_layers").get<int>(), 40);
        CHECK_EQ(n2.at("full_layers").get<int>(), 8);
        CHECK_EQ(n2.at("swa_window").get<int>(), 1024);
        CHECK_EQ(n2.at("thinking_budget_default").get<int>(), 4096);
        CHECK_EQ(j.at("model").at("n_layer").get<int>(), 24);   // the weights' count, not the executed one
    }
    {
        Config cfg;
        FakeBackend backend;   // any other model, Inkling 2 Mini included
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        CHECK(lgc::api::props(ctx).at("neutrino2").is_null());
    }
}

// The looped 27B (contrib/llama.cpp 0414-0422): what a served loop must say out loud - the
// count the context runs, the file's ceiling, the reserve's rows - and null for every other model.
TEST(props_reports_the_looped_27b_and_what_its_reserve_costs) {
    {
        Config cfg;
        cfg.llama_qwen35_loop_passes = 3;
        FakeBackend backend;
        backend.st.loaded               = true;
        backend.st.arch                 = "qwen35_loop";
        backend.st.n_layer              = 64;   // the weights' blocks, not the slot space
        backend.st.loop_present         = true;
        backend.st.loop_passes          = 3;
        backend.st.loop_passes_max      = 8;
        backend.st.loop_passes_reserved = 8;
        backend.st.loop_passes_file     = 4;
        backend.st.loop_state_rows      = 176;  // 64 + (8 - 1) x 16
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&            l = j.at("qwen35_loop");
        CHECK_EQ(l.at("passes").get<int>(), 3);
        CHECK_EQ(l.at("max_passes").get<int>(), 8);
        CHECK_EQ(l.at("reserved_passes").get<int>(), 8);
        CHECK_EQ(l.at("file_passes").get<int>(), 4);
        CHECK_EQ(l.at("switch").get<int>(), 3);
        // the reserve is why T = 4 pays 8 passes of memory, and the row count is where that shows
        CHECK_EQ(l.at("state_rows").get<int>(), 176);
        CHECK_EQ(j.at("model").at("n_layer").get<int>(), 64);
    }
    {
        Config      cfg;
        FakeBackend backend;   // any other model
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};
        CHECK(lgc::api::props(ctx).at("qwen35_loop").is_null());
    }
}

// --llama-dory-max-loops: /props names the largest count a request may run and, with it on, the
// effort -> loops map. Off: max_loops 0 and effort_loops null, nothing else moves.
// A Dory 2.0 model: /props reports arch=dory2, the loop count and KV source, physical block count
// (52) against the executed layers (14+24*loops+14), the attention KV cache layers and the per-loop
// GDP state layers, plus the dory2 effort map (low is 2 when the unit's count is 2 or more).
TEST(props_reports_the_dory2_extension) {
    Config      cfg;
    FakeBackend backend;
    backend.st.loaded                  = true;
    backend.st.arch                    = "dory2";
    backend.st.n_layer                 = 52;   // the weights' physical blocks
    backend.st.dory_present            = true;
    backend.st.dory.arch               = "dory2";
    backend.st.dory.loops              = 2;
    backend.st.dory.kv_mode            = "last_loop";
    backend.st.dory.loops_source       = "flag";
    backend.st.dory.kv_source          = "flag";
    backend.st.dory.physical_layers    = 52;
    backend.st.dory.executed_layers    = 14 + 24 * 2 + 14;
    backend.st.dory.table_layers       = 14 + 24 * 4 + 14;
    backend.st.dory.kv_layers          = 6;    // last_loop shares attention KV: 6
    backend.st.dory.gdp_state_layers   = 34;   // 6 + 11*2 + 6
    backend.st.dory.max_loops          = 4;
    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};
    const nlohmann::json j = lgc::api::props(ctx);
    const auto&          d = j.at("dory");
    CHECK_EQ(d.at("arch").get<std::string>(), std::string("dory2"));
    CHECK_EQ(d.at("loops").get<int>(), 2);
    CHECK_EQ(d.at("recurrent_kv").get<std::string>(), std::string("last_loop"));
    CHECK_EQ(d.at("physical_layers").get<int>(), 52);
    CHECK_EQ(d.at("executed_layers").get<int>(), 76);
    CHECK_EQ(d.at("kv_cache_layers").get<int>(), 6);
    CHECK_EQ(d.at("gdp_state_layers").get<int>(), 34);
    const auto& m = d.at("effort_loops");
    CHECK_EQ(m.at("unset").get<int>(), 2);
    CHECK_EQ(m.at("none").get<int>(), 1);
    CHECK_EQ(m.at("low").get<int>(), 2);     // dory2: low is 2 when unit_loops >= 2
    CHECK_EQ(m.at("medium").get<int>(), 2);
    CHECK_EQ(m.at("high").get<int>(), 4);
}

TEST(props_reports_the_dory_max_loops_and_the_effort_map) {
    auto dory_backend = [](FakeBackend& b, int loops, int max_loops) {
        b.st.loaded                  = true;
        b.st.arch                    = "dory";
        b.st.n_layer                 = 72;
        b.st.dory_present            = true;
        b.st.dory.loops              = loops;
        b.st.dory.kv_mode            = "last_loop";
        b.st.dory.loops_source       = "flag";
        b.st.dory.kv_source          = "flag";
        b.st.dory.physical_layers    = 72;
        b.st.dory.executed_layers    = 16 + 40 * loops + 16;
        b.st.dory.table_layers       = 16 + 40 * std::max(loops, max_loops) + 16;
        b.st.dory.kv_layers          = 36;
        b.st.dory.max_loops          = max_loops;
    };
    {   // off
        Config cfg;
        FakeBackend backend;
        dory_backend(backend, 2, 0);
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&          d = j.at("dory");
        CHECK_EQ(d.at("max_loops").get<int>(), 0);
        CHECK(d.at("effort_loops").is_null());
        CHECK_EQ(d.at("executed_layers").get<int>(), 112);
    }
    {   // on, no unit default effort: "unset" runs --llama-dory-loops
        Config cfg;
        FakeBackend backend;
        dory_backend(backend, 2, 4);
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&          d = j.at("dory");
        CHECK_EQ(d.at("max_loops").get<int>(), 4);
        CHECK_EQ(d.at("executed_layers").get<int>(), 112);   // the unit's own count, not the table's 192
        const auto& m = d.at("effort_loops");
        CHECK_EQ(m.size(), size_t{8});
        CHECK_EQ(m.at("unset").get<int>(), 2);
        CHECK_EQ(m.at("none").get<int>(), 1);
        CHECK_EQ(m.at("off").get<int>(), 1);
        CHECK_EQ(m.at("minimal").get<int>(), 1);
        CHECK_EQ(m.at("low").get<int>(), 1);
        CHECK_EQ(m.at("medium").get<int>(), 2);
        CHECK_EQ(m.at("high").get<int>(), 4);
        CHECK_EQ(m.at("xhigh").get<int>(), 4);
    }
    {   // on, with --chat-template-kwarg reasoning_effort=high: "unset" is the default effort's count
        Config cfg;
        cfg.chat_template_kwarg_defaults.emplace_back("reasoning_effort", "\"high\"");
        FakeBackend backend;
        dory_backend(backend, 2, 4);
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};
        const nlohmann::json j = lgc::api::props(ctx);
        const auto&          m = j.at("dory").at("effort_loops");
        CHECK_EQ(m.at("unset").get<int>(), 4);
        CHECK_EQ(m.at("low").get<int>(), 1);
    }
}

// --llama-dflash-gguf: /props says which drafter serves (one a context)
TEST(props_reports_the_dflash_drafter) {
    {
        Config cfg;
        cfg.llama_dflash_gguf = "/m/d.gguf";
        cfg.llama_dflash      = 7;
        FakeBackend backend;
        backend.st.loaded         = true;
        backend.st.dflash_enabled = true;
        backend.st.dflash_drafts  = 5;   // a drafter trained on a block of 6 caps --llama-dflash 7
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};

        const nlohmann::json j = lgc::api::props(ctx);
        CHECK_EQ(j.at("dflash").at("requested").get<std::string>(), std::string("on"));
        CHECK(j.at("dflash").at("enabled").get<bool>());
        CHECK_EQ(j.at("dflash").at("drafts").get<int>(), 5);   // what is served, not the flag
        CHECK(j.at("dflash").at("kind").is_null());              // the backend named no driver
        CHECK_EQ(j.at("mtp").at("requested").get<std::string>(), std::string("off"));
        CHECK(!j.at("mtp").at("enabled").get<bool>());
    }
    {
        // which driver serves the GGUF: Inkling 2's DSpark (dflash.has_markov_context) or DFlash2
        for (const char* kind : {"dspark", "dflash2"}) {
            Config cfg;
            cfg.llama_dflash_gguf = "/m/d.gguf";
            cfg.llama_dflash      = 7;
            FakeBackend backend;
            backend.st.loaded         = true;
            backend.st.dflash_enabled = true;
            backend.st.dflash_drafts  = 7;
            backend.st.dflash_kind    = kind;
            SlotPool slots(1);
            Context  ctx{&cfg, &backend, &slots};
            const nlohmann::json j = lgc::api::props(ctx);
            CHECK_EQ(j.at("dflash").at("kind").get<std::string>(), std::string(kind));
            CHECK_EQ(j.at("dflash").at("drafts").get<int>(), 7);
        }
    }
    {
        // requested but not (yet) loaded: no count to report
        Config cfg;
        cfg.llama_dflash_gguf = "/m/d.gguf";
        cfg.llama_dflash      = 7;
        FakeBackend backend;
        SlotPool    slots(1);
        Context     ctx{&cfg, &backend, &slots};

        const nlohmann::json j = lgc::api::props(ctx);
        CHECK_EQ(j.at("dflash").at("requested").get<std::string>(), std::string("on"));
        CHECK(!j.at("dflash").at("enabled").get<bool>());
        CHECK(j.at("dflash").at("drafts").is_null());
    }
    {
        Config      cfg;
        FakeBackend backend;
        backend.st.loaded = true;
        SlotPool slots(1);
        Context  ctx{&cfg, &backend, &slots};

        const nlohmann::json j = lgc::api::props(ctx);
        CHECK_EQ(j.at("dflash").at("requested").get<std::string>(), std::string("off"));
        CHECK(!j.at("dflash").at("enabled").get<bool>());
        CHECK(j.at("dflash").at("drafts").is_null());
    }
}

TEST(props_carries_none_of_the_retired_engines_fields) {
    Config cfg;
    FakeBackend backend;
    backend.st.id     = "model.gguf";
    backend.st.loaded = true;

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};

    const nlohmann::json j = lgc::api::props(ctx);
    CHECK(!j.contains("reservation"));
    for (const char* k : {"path", "kv_block_tokens", "kv_block_size", "prefix_cache", "prefix_cache_mib",
                          "gdn_checkpoint_budget_mib"})
        CHECK(!j.at("cache").contains(k));
    for (const char* k : {"ov_arch", "n_qsa_layer", "qsa", "arch_hash", "template_hash", "tokenizer_hash",
                          "n_gdn_layer", "n_attn_layer"})
        CHECK(!j.at("model").contains(k));

    // and /health no longer counts KV pages or a prefix cache
    const nlohmann::json h = lgc::api::health(ctx);
    CHECK(!h.contains("kv_blocks_free") && !h.contains("kv_blocks_total") && !h.contains("cache"));
}

TEST(props_stub_reports_null_rather_than_a_default) {
    // The stub backend loads nothing, so kv_precision, quant and arch stay
    // empty by construction (src/exec/backend_stub.cpp never touches them) --
    // null must mean "nothing served", not "f16 was served".
    Config cfg;
    cfg.stub = true;

    FakeBackend backend;
    backend.st.id        = "stub";
    backend.st.served_id = backend.st.id;
    backend.st.loaded    = true;
    backend.st.stub      = true;

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};

    const nlohmann::json j = lgc::api::props(ctx);
    CHECK(j.at("cache").at("kv_dtype").is_null());
    CHECK(j.at("model").at("quant").is_null());
    CHECK(j.at("model").at("architecture").is_null());
    CHECK(j.at("model").at("n_ctx_train").is_null());
}

// The non-thinking row: /props reports which row a thinking-off request gets,
// so the operator can see it. "configured" false means no --nothink-* flag and
// every request on the normal row, exactly as before.
TEST(props_reports_the_non_thinking_row) {
    Config      cfg;
    FakeBackend backend;
    backend.st.id         = "stub";
    backend.st.served_id  = backend.st.id;
    backend.st.loaded     = true;
    backend.st.n_ctx      = 256;

    SamplerDefaults& sd = backend.st.sampler_defaults;
    sd.nothink_row              = true;
    sd.nothink_temperature      = 0.7f;
    sd.nothink_top_p            = 0.8f;
    sd.nothink_top_k            = 35;
    sd.nothink_min_p            = 0.05f;
    sd.nothink_presence_penalty = 0.3f;

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};

    const nlohmann::json n = lgc::api::props(ctx).at("sampler_defaults").at("nothink");
    CHECK(n.at("configured").get<bool>());
    CHECK(n.at("temperature").get<float>() == 0.7f);
    CHECK(n.at("top_p").get<float>() == 0.8f);
    CHECK(n.at("top_k").get<int>() == 35);
    CHECK(n.at("min_p").get<float>() == 0.05f);
    CHECK(n.at("presence_penalty").get<float>() == 0.3f);

    // Unset fields are null, not a guessed value: they fall back to the
    // normal row, which is reported above them.
    sd = SamplerDefaults{};
    sd.nothink_row = true;
    sd.nothink_top_p = 0.8f;
    const nlohmann::json n2 = lgc::api::props(ctx).at("sampler_defaults").at("nothink");
    CHECK(n2.at("configured").get<bool>());
    CHECK(n2.at("temperature").is_null());
    CHECK(n2.at("top_p").get<float>() == 0.8f);
    CHECK(n2.at("top_k").is_null());

    // No --nothink-* flag: nothing configured
    sd = SamplerDefaults{};
    const nlohmann::json n3 = lgc::api::props(ctx).at("sampler_defaults").at("nothink");
    CHECK(!n3.at("configured").get<bool>());
    CHECK(n3.at("temperature").is_null());
}

TEST(props_reports_the_answer_rows_penalties) {
    // llava: /props must say which answer-row penalties are set, null for the
    // ones the operator left on the thinking row's value. Red before the keys.
    Config      cfg;
    FakeBackend backend;
    backend.st.id        = "stub";
    backend.st.served_id = backend.st.id;
    backend.st.loaded    = true;
    backend.st.n_ctx     = 256;

    SamplerDefaults& sd = backend.st.sampler_defaults;
    sd.answer_presence_penalty  = 1.5f;
    sd.answer_frequency_penalty = 0.3f;

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};
    const nlohmann::json a = lgc::api::props(ctx).at("sampler_defaults").at("answer");
    CHECK(a.at("presence_penalty").get<float>() == 1.5f);
    CHECK(a.at("frequency_penalty").get<float>() == 0.3f);

    sd = SamplerDefaults{};
    sd.answer_presence_penalty = 0.0f;   // explicitly set, still reported
    const nlohmann::json a2 = lgc::api::props(ctx).at("sampler_defaults").at("answer");
    CHECK(a2.at("presence_penalty").get<float>() == 0.0f);
    CHECK(a2.at("frequency_penalty").is_null());
}

TEST(props_reports_the_loop_guard_switch_and_thresholds) {
    // loop-guard: /props says which rung the server serves and its window,
    // threshold and grace, so a turn that ends "loop" is explained there.
    Config      cfg;
    FakeBackend backend;
    backend.st.id        = "stub";
    backend.st.served_id = backend.st.id;
    backend.st.loaded    = true;
    backend.st.n_ctx     = 256;

    backend.st.sampler_defaults.loop_guard          = LoopGuardMode::Ladder;
    backend.st.sampler_defaults.loop_guard_match     = LoopGuardMatch::Exact;
    backend.st.sampler_defaults.loop_guard_window    = 120;
    backend.st.sampler_defaults.loop_guard_threshold = 0.75f;
    backend.st.sampler_defaults.loop_guard_grace     = 30;
    backend.st.sampler_defaults.loop_guard_door_grace = 15;

    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};
    const nlohmann::json lg = lgc::api::props(ctx).at("sampler_defaults").at("loop_guard");
    CHECK_EQ(lg.at("mode").get<std::string>(), std::string("ladder"));
    CHECK_EQ(lg.at("match").get<std::string>(), std::string("exact"));
    CHECK_EQ(lg.at("window").get<int>(), 120);
    CHECK_EQ(lg.at("threshold").get<float>(), 0.75f);
    CHECK_EQ(lg.at("grace").get<int>(), 30);
    CHECK_EQ(lg.at("door_grace").get<int>(), 15);
}

// concept-mining item 6: /props names the active MTP draft cutoff, beside the
// other MTP settings, so a turn that decodes past a depth is explained.
TEST(props_reports_the_mtp_draft_depth_cutoff) {
    Config     cfg;
    cfg.llama_mtp = 5;
    FakeBackend backend;
    backend.st.loaded      = true;
    backend.st.mtp_enabled = true;
    SlotPool slots(1);
    Context  ctx{&cfg, &backend, &slots};
    CHECK_EQ(lgc::api::props(ctx).at("mtp").at("depth_max").get<int>(), 0);
    cfg.llama_mtp_depth_max = 32768;
    CHECK_EQ(lgc::api::props(ctx).at("mtp").at("depth_max").get<int>(), 32768);
}

// --chat-template-kwarg: /props shows the unit's configured defaults (the typed
// enable_thinking and every generic key), next to the sampler defaults. An
// empty object when none was given.
TEST(props_reports_the_chat_template_kwarg_defaults) {
    auto build = [](Config& cfg) {
        static FakeBackend backend;
        backend.st.id        = "model.gguf";
        backend.st.served_id = backend.st.id;
        backend.st.loaded    = true;
        static SlotPool slots(1);
        Context ctx{&cfg, &backend, &slots};
        return lgc::api::props(ctx);
    };
    Config none;
    const nlohmann::json a = build(none);
    CHECK(a.contains("chat_template_kwargs_default"));
    CHECK(a.contains("chat_template_kwargs_default") && a["chat_template_kwargs_default"].is_object());
    CHECK(!a.contains("chat_template_kwargs_default") || a["chat_template_kwargs_default"].empty());

    Config cfg;
    cfg.think_default = false;
    cfg.chat_template_kwarg_defaults = {{"force_nonempty_content", "true"}, {"tone", "\"warm\""}};
    const nlohmann::json b = build(cfg);
    const nlohmann::json d = b.contains("chat_template_kwargs_default") ? b["chat_template_kwargs_default"]
                                                                         : nlohmann::json::object();
    CHECK(d.value("enable_thinking", nlohmann::json()) == nlohmann::json(false));
    CHECK(d.value("force_nonempty_content", nlohmann::json()) == nlohmann::json(true));
    CHECK(d.value("tone", nlohmann::json()) == nlohmann::json("warm"));
}

TEST(props_carries_the_checkpoint_state) {
    // 1.8.1: a client can see that checkpoints are off and why (red: the key absent)
    Config      cfg;
    FakeBackend backend;
    SlotPool    slots(1);
    Context     ctx{&cfg, &backend, &slots};
    CHECK(lgc::api::props(ctx).at("checkpoints").is_null());   // the stub says nothing
    backend.st.checkpoints = "off: a q8_0 / q4_0 sliding-window cache cannot be restored on this backend in this release";
    const nlohmann::json j = lgc::api::props(ctx);
    CHECK(j.at("checkpoints").get<std::string>().rfind("off: ", 0) == 0);
}

TEST(props_carries_the_admission_tier_and_the_spill_verdict) {
    // 1.8.1: the tier decision and the guard's verdict are readable without the log.
    Config      cfg;
    FakeBackend backend;
    SlotPool    slots(1);
    Context     ctx{&cfg, &backend, &slots};
    backend.st.admission_tier      = "runs";
    backend.st.has_chat_template   = false;
    backend.st.mem_card            = 24480ull * 1024 * 1024;
    backend.st.mem_card_from_driver = true;
    backend.st.mem_spill_fits      = true;
    backend.st.mem_spill_refused   = false;
    backend.st.mem_spill_verdict   = "fits";
    backend.st.mem_fit_n_ctx       = 49152;
    backend.st.mem_fit_cache_flag_mib = 19107;
    backend.st.mem_fit_cache       = 19439ull * 1024 * 1024;
    const nlohmann::json j = lgc::api::props(ctx);
    CHECK_EQ(j.at("admission_tier").get<std::string>(), std::string("runs"));
    CHECK(!j.at("chat_template").at("present").get<bool>());
    const nlohmann::json& dm = j.at("device_memory");
    CHECK_EQ(dm.at("card_source").get<std::string>(), std::string("driver"));
    CHECK_EQ(dm.at("verdict").at("state").get<std::string>(), std::string("fits"));
    CHECK(dm.at("verdict").at("fits").get<bool>());
    CHECK_EQ(dm.at("verdict").at("fit_n_ctx").get<int>(), 49152);
    CHECK_EQ(dm.at("verdict").at("fit_cache_mib").get<int>(), 19107);
    CHECK_EQ(dm.at("verdict").at("fit_cache_bytes").get<long long>(), static_cast<long long>(19439) * 1024 * 1024);
    // a split reports the worst card's verdict
    backend.st.mem_spill_verdict = "allowed-spill";
    backend.st.mem_spill_fits    = false;
    backend.st.mem_worst_card    = 1;
    backend.st.mem_cards.clear();
    backend.st.mem_cards.push_back(lgc::CardMemoryStatus{24480ull * 1024 * 1024, 1, 2, 3, 4, 5, 6, 0, true, true, 49152, 0, 0, "fits"});
    backend.st.mem_cards.push_back(lgc::CardMemoryStatus{24480ull * 1024 * 1024, 7, 8, 9, 10, 11, 12, 0, true, false, 49152, 0, 0, "allowed-spill"});
    const nlohmann::json j2 = lgc::api::props(ctx);
    CHECK_EQ(j2.at("device_memory").at("verdict").at("state").get<std::string>(), std::string("allowed-spill"));
    CHECK_EQ(j2.at("device_memory").at("verdict").at("worst_card").get<int>(), 1);
    CHECK_EQ(j2.at("device_memory").at("cards").size(), 2u);
    CHECK_EQ(j2.at("device_memory").at("cards").at(1).at("state").get<std::string>(), std::string("allowed-spill"));
}

TEST(props_build_names_no_red_case_option_in_a_served_build) {
    // CMakeLists.txt's red-case options mark /props build.red_case; the packaging refuses
    // a binary that carries one. The unit suite is built without them: the array is empty.
    FakeBackend backend;
    Config     cfg;
    SlotPool   slots(1);
    Context    ctx{&cfg, &backend, &slots};
    const auto rc = lgc::api::props(ctx).at("build").at("red_case");
    CHECK(rc.is_array());
#ifdef ARCINT_ASSUME_KV_VIEW_WRITES
    CHECK_EQ(rc.size(), size_t{1});
#else
    CHECK_EQ(rc.size(), size_t{0});
#endif
}
