#include "core/dory.h"
#include "core/admission.h"
#include "api/handlers.h"
#include "harness.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace lgc;

// Dory 2.0 4B ('dory2', NVIDIA-Nemotron-Labs-Dory2.0-4B): a looped hybrid GDP + NoPE attention
// + ReLU2 MLP (contrib/llama.cpp patches 0614/0615). 52 physical blocks (14 input, 24 recurrent,
// 14 output), pattern M*- (M GDP, * attention, - MLP), 3072 wide, 24/8 heads, key length 128,
// 131072 vocab, 1..4 loops, max_loops 4. Pure decisions no model needed: admission, sizing,
// kv_layers/gdp_layers math, option refusal, effort/loop mapping and the explicit override.
namespace {

// the file's own dory2 metadata (code: the GGUF's keys)
DoryGguf file2() {
    DoryGguf g;
    g.arch        = "dory2";
    g.n_input     = 14;
    g.n_recurrent = 24;
    g.n_output    = 14;
    g.loops       = 4;
    g.max_loops   = 4;
    g.kv_mode     = "per_loop";
    g.pattern     = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
    return g;
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

ModelGeometry dory2_4b() { return {52, 3072, 24, 8, 128, 131072}; }
Admission admit(std::string_view arch, const ModelGeometry& g) { return admit_model(arch, g, false); }

}  // namespace

// ---- admission ----

TEST(dory2_admission_identity_and_geometry) {
    const ModelGeometry g = dory2_4b();
    const Admission a = admit("dory2", g);
    CHECK(a.model == AdmittedModel::Dory2_0_4B);
    // newly admitted with no measured card row yet: runs, so no promise is made; the table names
    // the Dory 2.0 dialect (ChatML framing, Qwen think pair, medium_effort mapping, the template's
    // XML call form and the bracketed kDory2ToolCalls/kDory2Args form) until the card gate passes (TQ #453)
    CHECK(a.tier == AdmissionTier::Runs);
    CHECK(dialect_of(a.model) == ChatDialect::Dory2);
    CHECK(dialect_of(a.model).dory2());
    CHECK(dialect_of(a.model).thinks_by_default());
    CHECK(dialect_of(a.model).replays_arguments_as_object());
    // near misses: physical count, width, heads, KV heads, head_dim and vocab are all part of the
    // identity. The executed count (76 at k=2, 124 at k=4) is not the physical count and is refused
    // with no identity (runs, neutral dialect)
    for (int field = 0; field < 6; ++field) {
        ModelGeometry m = g;
        switch (field) {
            case 0: m.n_layer = 76; break;
            case 1: m.n_embd = 2560; break;
            case 2: m.n_head = 16; break;
            case 3: m.n_head_kv = 4; break;
            case 4: m.head_dim = 256; break;
            default: m.n_vocab = 131073; break;
        }
        CHECK(admit("dory2", m).model == AdmittedModel::None);
        CHECK(admit("dory2", m).tier == AdmissionTier::Runs);
    }
}

TEST(dory2_admission_executed_counts_are_not_identity) {
    for (int k : {1, 2, 3, 4}) {
        ModelGeometry g = dory2_4b();
        g.n_layer       = 14 + 24 * k + 14;   // 52/76/100/124 executed; only 52 is the file's identity
        const Admission a = admit("dory2", g);
        CHECK(a.model == (k == 1 ? AdmittedModel::Dory2_0_4B : AdmittedModel::None));
    }
    // the dory1 identity is not the dory2 one
    const ModelGeometry dory1{72, 2560, 16, 4, 256, 131072};
    CHECK(admit("dory", dory1).model == AdmittedModel::Dory1_0_4B);
    CHECK(admit("dory2", dory1).model == AdmittedModel::None);
}

// ---- option refusal ----

TEST(dory2_option_refusal_flags) {
    const DoryOptions none;
    CHECK(has(dory_option_refusal("dory2", true, false, false, none), "--llama-mtp"));
    CHECK(has(dory_option_refusal("dory2", false, true, false, none), "--llama-dflash"));
    CHECK(has(dory_option_refusal("dory2", false, false, true, none), "--llama-layer-split"));
    CHECK(dory_option_refusal("dory2", false, false, false, none).empty());
    DoryOptions o;
    o.loops     = 2;
    o.kv_mode   = "per_loop";
    o.max_loops = 4;
    // per_loop max_loops is NOT refused on dory2 (GDP state is per-loop in both modes)
    CHECK(dory_option_refusal("dory2", false, false, false, o).empty());
    CHECK(has(dory_option_refusal("dory2", false, false, false, o, true), "--mmproj"));
    DoryOptions big = o;
    big.max_loops   = 5;
    CHECK(has(dory_option_refusal("dory2", false, false, false, big), "1 to 4"));
    DoryOptions low = o;
    low.loops       = 3;
    low.max_loops   = 2;
    CHECK(has(dory_option_refusal("dory2", false, false, false, low), "below --llama-dory-loops"));
    // the flags stay refused on any other arch, naming both dory families
    DoryOptions flags;
    flags.loops = 2;
    CHECK(has(dory_option_refusal("qwen35moe", false, false, false, flags), "--llama-dory-loops"));
    CHECK(has(dory_option_refusal("qwen35moe", false, false, false, flags), "'qwen35moe'"));
    CHECK(dory_option_refusal("qwen35moe", true, true, true, DoryOptions{}).empty());
}

// ---- resolve, kv_layers and gdp_state_layers math ----

TEST(dory2_resolve_serves_the_files_own_values) {
    DoryServed s;
    CHECK(dory_resolve(file2(), DoryOptions{}, s).empty());
    CHECK_EQ(s.arch, std::string("dory2"));
    CHECK_EQ(s.loops, 4);
    CHECK_EQ(s.kv_mode, std::string("per_loop"));
    CHECK_EQ(s.loops_source, std::string("gguf"));
    CHECK_EQ(s.kv_source, std::string("gguf"));
    CHECK_EQ(s.physical_layers, 52);
    CHECK_EQ(s.executed_layers, 124);   // 14 + 24 * 4 + 14
    CHECK_EQ(s.kv_layers, 15);          // per_loop at 4 loops: 2 + 3*4 + 1
    CHECK_EQ(s.gdp_state_layers, 56);   // 6 + 11*4 + 6
}

TEST(dory2_kv_and_gdp_layers_math_at_1_to_4_loops) {
    const struct { int k, kv_pl, kv_last, gdp; } rows[] = {
        { 1, 6, 6, 23 }, { 2, 9, 6, 34 }, { 3, 12, 6, 45 }, { 4, 15, 6, 56 } };
    for (const auto& r : rows) {
        DoryServed s;
        DoryOptions o;
        o.loops   = r.k;
        o.kv_mode = "per_loop";
        CHECK(dory_resolve(file2(), o, s).empty());
        CHECK_EQ(s.kv_layers, r.kv_pl);
        CHECK_EQ(s.gdp_state_layers, r.gdp);
        CHECK_EQ(s.executed_layers, 14 + 24 * r.k + 14);
        CHECK_EQ(s.physical_layers, 52);
        o.kv_mode = "last_loop";
        CHECK(dory_resolve(file2(), o, s).empty());
        CHECK_EQ(s.kv_layers, r.kv_last);
        CHECK_EQ(s.gdp_state_layers, r.gdp);   // GDP stays per-loop in last_loop mode
    }
}

TEST(dory2_resolve_refuses_bad_metadata) {
    DoryServed s;
    DoryGguf g = file2();
    g.loops = 0;
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "--llama-dory-loops"));
    DoryOptions o;
    o.loops = 2;
    CHECK(dory_resolve(g, o, s).empty());
    g = file2();
    g.loops = 5;
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "1 to 4"));
    g = file2();
    g.loops = 2;
    g.max_loops = 1;   // the file's ceiling is below the count
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "loop_conditioning.max_loops"));
    g = file2();
    g.kv_mode = "shared";
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "per_loop or last_loop"));
    g = file2();
    g.pattern.pop_back();
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "dory2.layer_pattern"));
    g = file2();
    g.pattern[0] = 'S';   // dory1's letter is not a dory2 block
    CHECK(has(dory_resolve(g, DoryOptions{}, s), "dory2.layer_pattern"));
    g = file2();
    g.n_recurrent = 0;
    CHECK(!dory_resolve(g, DoryOptions{}, s).empty());
}

TEST(dory2_max_loops_per_loop_and_last_loop) {
    DoryOptions o;
    o.loops     = 2;
    o.kv_mode   = "per_loop";
    o.max_loops = 4;
    DoryServed s;
    CHECK(dory_resolve(file2(), o, s).empty());   // accepted: per_loop is valid on dory2
    CHECK_EQ(s.max_loops, 4);
    CHECK_EQ(s.executed_layers, 76);              // 14 + 24*2 + 14
    CHECK_EQ(s.table_layers, 124);                // tables at maximum 4 loops
    CHECK(dory_check_loaded(s, 124, 52).empty());
    CHECK(!dory_check_loaded(s, 76, 52).empty());
    CHECK(dory_check_max(4, 2, 4).empty());
    CHECK(has(dory_check_max(4, 2, 2), "did not take effect"));
    // N above the file's loop_conditioning.max_loops is refused
    DoryGguf g = file2();
    g.max_loops = 3;
    o           = DoryOptions{};
    o.loops     = 2;
    o.kv_mode   = "last_loop";
    o.max_loops = 4;
    CHECK(has(dory_resolve(g, o, s), "loop_conditioning.max_loops"));
    o.max_loops = 3;
    CHECK(dory_resolve(g, o, s).empty());
    // the boot line names the dory2 family and both cache layer counts
    CHECK(has(dory2_boot_line(s), "dory2: loops 2"));
    CHECK(has(dory2_boot_line(s), "per request up to 3"));
    CHECK(has(dory2_boot_line(s), "52 blocks"));
    CHECK(has(dory2_boot_line(s), "76 layers executed"));
    CHECK(has(dory2_boot_line(s), "6 KV cache layers"));
    CHECK(has(dory2_boot_line(s), "34 GDP state layers"));
}

// ---- memory & VRAM sizing ----

TEST(dory2_gdp_state_bytes_are_900kib_a_layer_a_slot) {
    // measured-here from libllama's own RS lines at CPU load: Dory2.0 4 loops per_loop 56 GDP layers
    // = 49.22 MiB (R 7.22, S 42.00); 23 GDP layers = 20.21 MiB (R 2.96, S 17.25). 900 KiB a layer a
    // slot: R 135,168 bytes + S 786,432 bytes.
    const double kMiB = 1024.0 * 1024.0;
    CHECK(kDory2GdpStateBytesPerLayer == 921600);
    CHECK(std::abs(static_cast<double>(kDory2GdpStateBytesPerLayer) / kMiB - 900.0 / 1024.0) < 0.0001);
    CHECK(std::abs(static_cast<double>(dory2_gdp_state_bytes(56, 1)) / kMiB - 49.22) < 0.05);
    CHECK(std::abs(static_cast<double>(dory2_gdp_state_bytes(23, 1)) / kMiB - 20.21) < 0.05);
    // two lanes (cp.n_seq_max 2) double the recurrent state buffer; zero layers is zero
    CHECK_EQ(dory2_gdp_state_bytes(56, 2), 2 * dory2_gdp_state_bytes(56, 1));
    CHECK_EQ(dory2_gdp_state_bytes(0, 4), std::uint64_t{0});
    CHECK_EQ(dory2_gdp_state_bytes(34, 0), std::uint64_t{0});
}

TEST(dory2_kv_bytes_are_the_attention_kv_only) {
    const std::uint64_t gib = 1ull << 30;
    // 6 attention KV layers, 8 KV heads of 128, 32,768 cells: f16 = 768 MiB (2*2 bytes, 1024*6*32768)
    const std::uint64_t f16 = dory2_kv_bytes(6, 8, 128, 32768, "f16", "f16");
    CHECK_EQ(f16, std::uint64_t{6} * 1024 * 32768 * 4);
    CHECK(dory2_kv_bytes(15, 8, 128, 32768, "f16", "f16") > dory2_kv_bytes(6, 8, 128, 32768, "f16", "f16"));
    CHECK(dory2_kv_bytes(15, 8, 128, 32768, "q8_0", "q4_0") < dory2_kv_bytes(15, 8, 128, 32768, "f16", "f16"));
    (void)gib;
    // dory2_start_forecast composes the terms; the 0.90 MiB GDP term is included in the total
    const Dory2StartForecast f =
        dory2_start_forecast(7800ull << 20, 15, 56, 1, "q8_0", "q4_0", 32768, 1, false, 0, 512);
    CHECK_EQ(f.cells, std::int64_t{32768});
    CHECK_EQ(f.card.gdp, dory2_gdp_state_bytes(56, 1));
    CHECK_EQ(f.card.kv, dory2_kv_bytes(15, 8, 128, 32768, "q8_0", "q4_0"));
    CHECK_EQ(f.card.compute, dory_compute_bytes(32768, 512));
    CHECK_EQ(f.card.total(), f.card.weights + f.card.kv + f.card.gdp + f.card.compute + f.card.backend);
    // slots: 2 lanes doubles the GDP state
    const Dory2StartForecast f2 =
        dory2_start_forecast(7800ull << 20, 15, 56, 2, "q8_0", "q4_0", 32768, 2, false, 0, 512);
    CHECK_EQ(f2.card.gdp, 2 * f.card.gdp);
    // the forecast line names every Dory2 term and reports the total in MiB
    const std::string line = dory2_forecast_line(f.card, 24ull << 30, 512, true);
    CHECK(has(line, "dory2: card memory forecast"));
    CHECK(has(line, "GDP state"));
    // the fit warning names the GDP term and its slots when past the card
    const Dory2StartForecast f2w =
        dory2_start_forecast(16000ull << 20, 15, 56, 2, "q8_0", "q4_0", 32768, 2, false, 0, 512);
    const std::string w = dory2_fit_warning(f2w.card, 16ull << 30, 32768, 6, 56, 2, "q8_0", "q4_0");
    CHECK(has(w, "GDP state"));
    CHECK(has(w, "2 slots"));
}

// ---- effort/loop mapping and explicit override ----

TEST(dory2_effort_map_each_level) {
    CHECK_EQ(dory2_loops_for_effort("", 2, 4), 2);        // unset: the unit's count
    CHECK_EQ(dory2_loops_for_effort("", 4, 4), 4);
    for (const char* e : {"none", "off", "minimal"}) CHECK_EQ(dory2_loops_for_effort(e, 2, 4), 1);
    // low: 1 or 2 depending on the unit's count
    CHECK_EQ(dory2_loops_for_effort("low", 4, 4), 2);
    CHECK_EQ(dory2_loops_for_effort("low", 2, 4), 2);
    CHECK_EQ(dory2_loops_for_effort("low", 1, 4), 1);
    CHECK_EQ(dory2_loops_for_effort("medium", 1, 4), 2);
    CHECK_EQ(dory2_loops_for_effort("high", 1, 4), 4);
    CHECK_EQ(dory2_loops_for_effort("xhigh", 1, 4), 4);
    // exact and case-sensitive
    CHECK_EQ(dory2_loops_for_effort("HIGH", 1, 4), 0);
    CHECK_EQ(dory2_loops_for_effort("ultra", 3, 4), 0);
    // capped at max_loops, never below 1
    CHECK_EQ(dory2_loops_for_effort("high", 2, 3), 3);
    CHECK_EQ(dory2_loops_for_effort("medium", 1, 1), 1);
    CHECK_EQ(dory2_loops_for_effort("low", 4, 1), 1);
    // /props map order and unset rule
    const auto m = dory2_effort_map(2, 4);
    CHECK_EQ(m.size(), static_cast<size_t>(8));
    CHECK_EQ(m[0].first, std::string("unset"));
    CHECK_EQ(m[0].second, 2);
    CHECK_EQ(m[4].first, std::string("low"));
    CHECK_EQ(m[4].second, 2);
    CHECK_EQ(m[7].first, std::string("xhigh"));
    CHECK_EQ(m[7].second, 4);
    const auto high = dory2_effort_map(2, 4, "high");
    CHECK_EQ(high[0].second, 4);
}

TEST(dory2_override_and_request_loops) {
    int n = 0;
    // explicit num_loops wins over the effort (all levels)
    DoryLoopOverride ov;
    ov.present = true;
    ov.is_int  = true;
    ov.value   = 3;
    CHECK(dory2_request_loops(ov, true, true, "high", 2, 4, n).empty());
    CHECK_EQ(n, 3);
    // a non-int (bool/string/float) or out-of-range override is refused, naming num_loops
    ov.is_int = false;
    ov.value  = 2;
    CHECK(has(dory2_request_loops(ov, true, true, "high", 2, 4, n), "num_loops"));
    CHECK_EQ(n, 0);
    ov.is_int = true;
    ov.value  = 5;
    CHECK(has(dory2_request_loops(ov, false, true, "", 2, 4, n), "num_loops"));
    ov.value  = 0;
    CHECK(has(dory2_request_loops(ov, false, true, "", 2, 4, n), "num_loops"));
    ov.value  = -1;
    CHECK(has(dory2_request_loops(ov, false, true, "", 2, 4, n), "num_loops"));
    // no override: the effort map (low -> 2 on unit count 2)
    DoryLoopOverride none;
    CHECK(dory2_request_loops(none, true, true, "low", 2, 4, n).empty());
    CHECK_EQ(n, 2);
    CHECK(dory2_request_loops(none, true, true, "medium", 1, 4, n).empty());
    CHECK_EQ(n, 2);
    CHECK(dory2_request_loops(none, false, true, "", 3, 4, n).empty());
    CHECK_EQ(n, 3);
    // wrong level or non-string effort still refused, never a fallback
    CHECK(has(dory2_request_loops(none, true, true, "HIGH", 2, 4, n), "none, off, minimal, low, medium, high, xhigh"));
    CHECK(has(dory2_request_loops(none, true, false, "", 2, 4, n), "must be a string"));
    // the override validator's own contract
    int lo = 0;
    CHECK(dory_override_loops(1, 1, 4, lo).empty());
    CHECK_EQ(lo, 1);
    CHECK(dory_override_loops(1, 4, 4, lo).empty());
    CHECK_EQ(lo, 4);
    CHECK(has(dory_override_loops(1, 5, 4, lo), "[1, 4]"));
    CHECK(has(dory_override_loops(0, 2, 4, lo), "integer"));
}

// ---- request parsing and prepare_chat path ----

namespace {
class ByteTokenizer final : public Tokenizer {
public:
    std::vector<int> encode(std::string_view text) override { return std::vector<int>(text.begin(), text.end()); }
    std::string      decode(const std::vector<int>& ids) override { return std::string(ids.begin(), ids.end()); }
    std::string      decode_one(int id) override { return std::string(1, static_cast<char>(id)); }
    int              eos_id() const override { return 0; }
};
class D2FakeBackend final : public Backend {
public:
    ModelStatus        st;
    const ModelStatus& status() const override { return st; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest& req) const override {
        std::string out;
        for (const ChatMessage& m : req.messages) out += m.content;
        return out;
    }
    FinishReason generate(const GenerationInput&, int, const TokenCallback&, GenerationStats&) override {
        return FinishReason::Stop;
    }

private:
    ByteTokenizer tok_;
};
struct D2Unit {
    Config                cfg;
    D2FakeBackend         backend;
    lgc::api::SlotPool    slots{1};
    lgc::api::Context     ctx;
    explicit D2Unit(int max_loops = 4) {
        cfg.stub = true;
        backend.st.id          = "dory2";
        backend.st.served_id   = "dory2";
        backend.st.arch        = "dory2";
        backend.st.loaded      = true;
        backend.st.n_ctx       = 512;
        backend.st.n_ctx_train = 512;
        backend.st.dory_present      = true;
        backend.st.dory.arch         = "dory2";
        backend.st.dory.loops        = 2;
        backend.st.dory.max_loops    = max_loops;
        ctx.cfg     = &cfg;
        ctx.backend = &backend;
        ctx.slots   = &slots;
    }
};
nlohmann::json d2_chat_body(nlohmann::json extra = nlohmann::json::object()) {
    nlohmann::json b{{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})}, {"max_tokens", 1}};
    for (auto it = extra.begin(); it != extra.end(); ++it) b[it.key()] = it.value();
    return b;
}
int d2_prepared(D2Unit& u, const nlohmann::json& body, std::string* msg = nullptr) {
    lgc::api::PreparedChat prep;
    const auto             err = lgc::api::prepare_chat(u.ctx, body, prep);
    if (err) {
        CHECK_EQ(err->status, 400);
        if (msg) *msg = err->body.at("error").at("message").get<std::string>();
        return -1;
    }
    return prep.input.dory_loops;
}
}  // namespace

TEST(dory2_request_override_paths) {
    D2Unit u(4);
    // the effort map reaches the input
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"reasoning_effort", "none"}})), 1);
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"reasoning_effort", "low"}})), 2);   // low on unit count 2 -> 2
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"reasoning_effort", "medium"}})), 2);
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"reasoning_effort", "high"}})), 4);
    CHECK_EQ(d2_prepared(u, d2_chat_body()), 2);
    // explicit override via vllm_xargs (extra_body spelling) and chat_template_kwargs
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"vllm_xargs", {{"num_loops", 3}}}})), 3);
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"chat_template_kwargs", {{"num_loops", 1}}}})), 1);
    // the explicit override wins over an effort in the same request
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"reasoning_effort", "high"}, {"vllm_xargs", {{"num_loops", 1}}}})), 1);
    // out of range, bool, string: refused naming num_loops
    std::string msg;
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"vllm_xargs", {{"num_loops", 5}}}}), &msg), -1);
    CHECK(has(msg, "num_loops"));
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"vllm_xargs", {{"num_loops", true}}}})), -1);
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"chat_template_kwargs", {{"num_loops", "2"}}}})), -1);
    CHECK_EQ(d2_prepared(u, d2_chat_body({{"vllm_xargs", {{"num_loops", nullptr}}}})), 2);   // null = absent
    // a unit with max_loops 3 caps the override
    D2Unit capped(3);
    CHECK_EQ(d2_prepared(capped, d2_chat_body({{"vllm_xargs", {{"num_loops", 3}}}})), 3);
    CHECK_EQ(d2_prepared(capped, d2_chat_body({{"vllm_xargs", {{"num_loops", 4}}}})), -1);
    // flag off: no count, no refusal of an override
    D2Unit off(0);
    CHECK_EQ(d2_prepared(off, d2_chat_body({{"vllm_xargs", {{"num_loops", 9}}}})), 0);
}
