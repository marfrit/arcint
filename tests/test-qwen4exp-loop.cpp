// Tests for the looped Flash-Next port (qwen4exp_loop): the T=1 stock path, the per-pass
// cache slots and the v3 loader contract. CPU only, synthetic fixture, no download.
//
// Fixture: tools/qwen4-loop-fixture.py writes a dense qwen4exp model and the qwen4exp_loop variant
// of the same weights, with and without an MTP block. See that file for the schema.
//
// R1  T=1 is stock qwen4exp, to the bit - also when the slot space is reserved for more.
// R2  a file with no MTP block loads, and is stock at T=1 as well (the shipped Flash-Next GGUF is
//     48 blocks with no nextn_predict_layers; its MTP head is a separate artifact).
// R4  the cache-slot space, the slot -> physical layer map, shared weight bytes, and the reserve:
//     slots for loop.max_passes unless LLAMA_QWEN4EXP_LOOP_PASSES says less, loop.count reaches the
//     caller as the file's default, and a context refuses a count it cannot run with a reason.
// R6  the loader's key and shape contract, the LoopCD knobs, and its refusals.
// R3  a file whose adapter is arithmetically zero is the unlooped model at every pass count, to the
//     bit - which is what pins the entry, the mixers, the LoRA and the coda to the state.
// R5  a live adapter moves the forward at T=2 and moves it again at every further pass; T=1 stays
//     the unlooped model, because pass 0 runs the file's blocks unchanged.
// R7  positions follow tokens, not passes.
// R8  the loop builds and runs with the MTP block loaded (R2 is the n_layer_nextn == 0 half).
// R9  a q_proj adapter over half the fused attn_q is refused; the fused width is what loads.
// C1  LoopCD at omega 0 is the graph without the block, to the bit, at every pass count; T=1 never
//     enters it; and with omega above 0 the block fires and the reference step is observable from T=3.
// C2  the numerical rails (the outlier threshold, the orbit damper) are off on a fresh context, off is
//     the unrailled graph, a rail only moves what its formula moves, and a domain violation is refused.
// C3  rms_mode and rms_match are three different arithmetic, a file without the mode keys is the
//     default pair, and both builders agree with the reference formula element for element.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"   // ggml_graph_compute_with_ctx (the formula oracles)
#include "../src/llama-ext.h"      // llama_set_embeddings_nextn / llama_get_embeddings_nextn
#include "../src/loop-cd.h"  // loop_cd_hidden, loop_riccati_damp (the builders under test)

#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); ++n_failed; } } while (0)

// the reason a refusal gave, so a test can tell "beyond the reserve" from "no graph for that count"
// instead of accepting any false return. LLAMA_TEST_LOG=1 shows the errors as they arrive.
static std::string g_log;

static void test_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_log += text;
        if (getenv("LLAMA_TEST_LOG")) {
            fprintf(stderr, "%s", text);
        }
    }
}

static bool refused(const char * why) {
    return g_log.find(why) != std::string::npos;
}

static std::string model_path(const char * name) {
    static const std::string dir = (std::filesystem::temp_directory_path() / "qwen4exp-loop-fixture").string();
    std::filesystem::create_directories(dir);
    return dir + "/qwen4exp-loop-" + name;
}

// write the fixture pair (and the mutated variants the refusal tests need)
static bool make_fixtures() {
    const std::string py = QWEN4_LOOP_FIXTURE;
    struct Var { const char * tag; const char * mutate; const char * extra; };
    const Var vars[] = {
        { "loop",      "none",            ""           },
        { "nomtp",     "none",            "--no-mtp"   },
        { "cdprev",    "cd-prev",         ""           },
        { "nokeys",    "skip-loop-keys",  ""           },
        { "notensor",  "skip-loop-tensors", ""         },
        { "badcount",  "bad-count",       ""           },
        { "badstart",  "bad-start",       ""           },
        { "badcoda",   "bad-coda",        ""           },
        { "badrank",   "bad-rank",        ""           },
        { "badalpha",  "bad-alpha",       ""           },
        { "badhc",     "bad-hc-count",    ""           },
        { "badcd",     "bad-cd",          ""           },
        { "badcdref",  "bad-cd-ref",      ""           },
        { "overlap",   "overlap-mtp",     ""           },
        { "dflash",    "dflash",          ""           },
        // the rank keys, in both generations and split apart (defect D1: the converter writes
        // loop.entry_rank and loop.mixer_rank and no loop.gate_rank at all)
        { "legacy",    "legacy-ranks",    ""           },
        { "noranks",   "no-ranks",        ""           },
        { "badentryrank", "bad-entry-rank", ""         },
        { "badmixerrank", "bad-mixer-rank", ""         },
        { "splitranks",  "none",          "--entry-rank 128 --mixer-rank 64" },
        // the graph's own fixtures: an adapter that is arithmetically absent, an adapter at full
        // amplitude, and a q_proj adapter over half the fused projection
        { "zeroadapter", "zero-adapter",  "" },
        { "fulladapter", "full-adapter",  "" },
        { "qprojhalf",   "qproj-half-width", "" },
        // R14: the plain file with one attention family's LoRA B zeroed. A family the graph
        // applies answers differently; a family it looks up under a name the file does not
        // carry does not.
        { "gdnloraoff",   "linear-attn-lora-dead", "" },
        { "saloraoff",    "self-attn-lora-dead",   "" },
        // A trunk whose coda is empty, which is the shape where the graph's
        // crop_before_nextn arm falls to the trunk's own exit; and the artifact's own shape, a file
        // that adapts FEWER blocks behind the core than the trunk holds (R12).
        { "nocoda",      "none",         "--n-coda 0" },
        { "nocoda-live", "full-adapter", "--n-coda 0" },
        { "shortcoda",   "short-coda",   "" },
        // R12: 4 blocks behind the core, 2 of them adapted (blk.6, blk.7 carry loop_lora; blk.8, blk.9
        // do not), the shipped Flash-Next relation at fixture scale. The second file of each pair
        // scales blk.8.ffn_down.weight, a weight of the UNADAPTED tail, so a graph that stops at the
        // coda answers bit-identically and the walk is what is under test.
        { "tail",        "full-adapter", "--n-tail 2" },
        { "tailpert",    "full-adapter", "--n-tail 2 --perturb-tail 1.25" },
        { "codafree",    "full-adapter", "--n-coda 0 --n-tail 2" },
        { "codafreepert", "full-adapter", "--n-coda 0 --n-tail 2 --perturb-tail 1.25" },
        // LoopCD: one adapter, one weight set, only the LoopCD keys differing (SPEC §8 C1-C3)
        { "cd_off",        "full-adapter", "--cd-omega 0.0  --cd-ref first" },
        { "cd_offprev",    "full-adapter", "--cd-omega 0.0  --cd-ref prev" },
        { "cd_none",       "full-adapter", "--cd-omega 0.15 --cd-ref absent" },
        { "cd_first",      "full-adapter", "--cd-omega 0.15 --cd-ref first" },
        { "cd_prev",       "full-adapter", "--cd-omega 0.15 --cd-ref prev" },
        { "cd_stream",     "full-adapter", "--cd-omega 0.15 --cd-ref first --cd-rms-mode per_stream" },
        { "cd_nomatch",    "full-adapter", "--cd-omega 0.15 --cd-ref first --no-cd-rms-match" },
        { "cd_nomodekeys", "full-adapter", "--cd-omega 0.15 --cd-ref first --skip-mode-keys" },
        { "cd_noref",      "full-adapter", "--cd-omega 0.15 --skip-cd-ref" },
    };
    for (const auto & v : vars) {
        const std::string out = model_path(v.tag);
        const std::string cmd = "python3 '" + py + "' --out '" + out + ".gguf' --mutate " + v.mutate +
                                (v.extra[0] ? std::string(" ") + v.extra : std::string()) + " > /dev/null";
        if (std::system(cmd.c_str()) != 0) {
            printf("SKIP: the fixture generator did not run (%s)\n", cmd.c_str());
            return false;
        }
    }
    return true;
}

// the slot space is reserved at load; LLAMA_QWEN4EXP_LOOP_PASSES is how a test asks for another
// reserve than the artifact's maximum
struct loaded {
    llama_model * model = nullptr;

    loaded(const std::string & path, int reserve = -1, bool with_mtp = false) {
        if (reserve > 0) {
            const std::string v = std::to_string(reserve);
            setenv("LLAMA_QWEN4EXP_LOOP_PASSES", v.c_str(), 1);
        } else {
            unsetenv("LLAMA_QWEN4EXP_LOOP_PASSES");
        }
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mtp     = with_mtp;   // the MTP head is not loaded unless the caller asks
        g_log.clear();
        model = llama_model_load_from_file(path.c_str(), mp);
    }

    ~loaded() { if (model) { llama_model_free(model); } unsetenv("LLAMA_QWEN4EXP_LOOP_PASSES"); }
    operator bool() const { return model != nullptr; }
};

struct ctxed {
    llama_context * ctx = nullptr;

    ctxed(llama_model * model, uint32_t n_ctx = 256) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = 64;
        cp.n_seq_max       = 1;
        cp.n_ubatch        = 64;
        ctx = llama_init_from_model(model, cp);
    }

    ~ctxed() { if (ctx) { llama_free(ctx); } }
    operator bool() const { return ctx != nullptr; }
};

static std::vector<float> logits(llama_context * ctx, llama_model * model, const std::vector<llama_token> & tokens) {
    llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(tokens.data()), tokens.size());
    if (llama_decode(ctx, batch) != 0) {
        return {};
    }
    const float * l = llama_get_logits(ctx);
    if (!l) {
        return {};
    }
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return std::vector<float>(l, l + n);
}

static std::vector<llama_token> tokenize(llama_model * model, const std::string & text) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> out(256);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(),
                           false, true);
    if (n <= 0) {
        out.clear();
        out.push_back(llama_vocab_bos(vocab));
        return out;
    }
    out.resize(n);
    return out;
}

// the fixture's blocks: 3 prelude + 3 core + 2 coda (+ 1 MTP unless --no-mtp), hc = 4 streams
static const int n_phys   = 8;   // blocks in the loop file, without the MTP block
static const int core_start = 3;
static const int core_end   = 6;
static const int n_core     = 3;
static const int max_passes = 8;   // the artifact's ceiling and, by default, the reserve
static const int file_count = 2;   // the fixture's loop.count: the pass count it was trained at

// the slot map of a reserve of R passes: the file's blocks, then R-1 copies of the core
static int slot_phys(int il) {
    return il < n_phys ? il : core_start + (il - n_phys) % n_core;
}

// T=1 of a looped file is the unlooped model: same weights, same blocks, same numbers. Checked both
// with the reserve at the file's own pass count and - the point of the reserve mechanism - at the
// artifact's maximum, where the extra slots exist and must not enter the graph.
static void check_stock_identity(const char * tag) {
    loaded base(std::string(model_path(tag)) + ".base.gguf");
    loaded loop(model_path(tag) + ".gguf");
    if (!base || !loop) {
        CHECK(false, "%s: loading the base (%d) or the loop model (%d) failed", tag, (bool) base, (bool) loop);
        return;
    }

    CHECK(llama_model_n_layer_nextn(base.model) == llama_model_n_layer_nextn(loop.model),
          "%s: the MTP block count differs", tag);
    CHECK(llama_model_loop_layer_phys(loop.model, 0) == 0, "%s: slot 0 must be physical layer 0", tag);

    ctxed cb(base.model);
    ctxed cl(loop.model);
    if (!cb || !cl) {
        CHECK(false, "%s: context creation failed (base %d, loop %d)", tag, (bool) cb, (bool) cl);
        return;
    }
    CHECK(llama_get_loop_passes(cl.ctx) == 1, "%s: a fresh context runs one pass, got %d",
          tag, (int) llama_get_loop_passes(cl.ctx));

    const std::vector<std::string> prompts = { "aaaa", "aaaa bbbb cccc dddd", "bbbb cccc dddd eeee ffff" };
    for (const auto & p : prompts) {
        const auto tokens = tokenize(base.model, p);
        const auto a = logits(cb.ctx, base.model, tokens);
        const auto b = logits(cl.ctx, loop.model, tokens);
        CHECK(a.size() == b.size() && !a.empty(), "%s: no logits for '%s'", tag, p.c_str());
        if (a.size() != b.size() || a.empty()) {
            continue;
        }
        int n_diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) { ++n_diff; }
        }
        CHECK(n_diff == 0, "%s: '%s' differs in %d of %zu logits", tag, p.c_str(), n_diff, a.size());
        const auto id = std::max_element(a.begin(), a.end()) - a.begin();
        const auto jd = std::max_element(b.begin(), b.end()) - b.begin();
        CHECK(id == jd, "%s: '%s' picks a different token", tag, p.c_str());
    }
}

static void test_r1_stock_identity() {
    printf("R1: T=1 is the stock qwen4exp path\n");
    check_stock_identity("loop");
}

static void test_r2_no_mtp() {
    printf("R2: a file with no MTP block\n");

    loaded loop(model_path("nomtp") + ".gguf");
    if (!loop) {
        CHECK(false, "R2: the no-MTP file must load: %s", g_log.c_str());
        return;
    }
    CHECK(llama_model_n_layer_nextn(loop.model) == 0, "R2: no nextn_predict_layers means no MTP layer, got %d",
          (int) llama_model_n_layer_nextn(loop.model));
    CHECK(llama_model_n_layer(loop.model) == n_phys + (max_passes - 1) * n_core,
          "R2: the slot space of a no-MTP file is %d, got %d", n_phys + (max_passes - 1) * n_core,
          (int) llama_model_n_layer(loop.model));
    // the layer list ends with the last slot: no row behind it belongs to a head this file does not have
    for (int il = 0; il < (int) llama_model_n_layer(loop.model); ++il) {
        CHECK(llama_model_loop_layer_phys(loop.model, il) < n_phys,
              "R2: slot %d maps to physical block %d, outside the %d blocks of the file",
              il, llama_model_loop_layer_phys(loop.model, il), n_phys);
    }
    check_stock_identity("nomtp");
}

static void test_r4_slots() {
    printf("R4: cache slots, weight sharing and the reserve\n");

    // the default reserve is the artifact's maximum, so a served context can raise T without a reload
    loaded dflt(model_path("loop") + ".gguf");
    if (!dflt) {
        CHECK(false, "R4: the default load failed: %s", g_log.c_str());
        return;
    }
    CHECK(llama_model_loop_passes_max(dflt.model) == max_passes, "R4: the artifact's ceiling is %d, got %d",
          max_passes, (int) llama_model_loop_passes_max(dflt.model));
    CHECK(llama_model_loop_passes_reserved(dflt.model) == max_passes,
          "R4: the default reserve is the ceiling, got %d", (int) llama_model_loop_passes_reserved(dflt.model));
    CHECK(llama_model_loop_passes_default(dflt.model) == file_count,
          "R4: the file's loop.count %d must reach the caller, got %d",
          file_count, (int) llama_model_loop_passes_default(dflt.model));
    CHECK(llama_model_n_layer(dflt.model) == n_phys + (max_passes - 1) * n_core,
          "R4: the default slot space is %d, got %d", n_phys + (max_passes - 1) * n_core,
          (int) llama_model_n_layer(dflt.model));

    // a reserve below the file's own pass count could not run the model it describes: a refusal, and
    // from loop.count up the slot space is the map of the reserve, whatever it is
    {
        loaded tight(model_path("loop") + ".gguf", file_count - 1);
        CHECK(!tight, "R4: reserving %d passes for a file that runs %u must be refused",
              file_count - 1, file_count);
        CHECK(refused("cannot run loop.count"), "R4: the reserve refusal must name loop.count, said: %s",
              g_log.c_str());
    }
    for (int R = file_count; R <= max_passes; ++R) {
        loaded loop(model_path("loop") + ".gguf", R);
        if (!loop) {
            CHECK(false, "R4: reserving %d passes failed: %s", R, g_log.c_str());
            return;
        }
        CHECK(llama_model_loop_passes_reserved(loop.model) == (uint32_t) R,
              "R4: R=%d: the reserve is %d", R, (int) llama_model_loop_passes_reserved(loop.model));
        CHECK(llama_model_loop_passes_default(loop.model) == (uint32_t) file_count,
              "R4: R=%d: the file's loop.count must not move with the reserve", R);
        const int32_t n_layer = llama_model_n_layer(loop.model);
        CHECK(n_layer == n_phys + (R - 1) * n_core, "R4: R=%d: n_layer %d != %d",
              R, (int) n_layer, n_phys + (R - 1) * n_core);
        CHECK(llama_model_n_layer_nextn(loop.model) == 1, "R4: R=%d: the MTP block must stay", R);

        for (int il = 0; il < n_layer; ++il) {
            const int ip = llama_model_loop_layer_phys(loop.model, il);
            CHECK(ip == slot_phys(il), "R4: R=%d: layer_phys(%d) = %d, expected %d", R, il, ip, slot_phys(il));
            // weights alias, state does not: a slot keeps its own index for the cache
            CHECK(il < n_phys || il != ip, "R4: R=%d: slot %d maps to itself, its state would alias", R, il);
            CHECK(llama_model_loop_shares_weights(loop.model, il) == (il >= n_phys),
                  "R4: R=%d: layer %d weight sharing %d", R, il, (int) (il >= n_phys));
        }
    }

    // the ceiling of llama_set_loop_passes is the reserve, not the request: above it the count has no
    // cache rows, so the setter refuses with the reason and leaves the context as it was
    ctxed c(dflt.model);
    if (!c) {
        CHECK(false, "R4: context creation failed");
        return;
    }
    g_log.clear();
    CHECK(!llama_set_loop_passes(c.ctx, 0), "R4: zero passes must be refused");
    CHECK(!llama_set_loop_passes(c.ctx, max_passes + 1), "R4: a count above the reserve must be refused");
    CHECK(refused("outside the 1..8 this model reserved"), "R4: the refusal must name the reserve, said: %s",
          g_log.c_str());
    CHECK(!llama_set_loop_passes(c.ctx, 1u << 20), "R4: an absurd count must be refused");
    CHECK(llama_set_loop_passes(c.ctx, 1), "R4: one pass must be accepted");
    CHECK(llama_get_loop_passes(c.ctx) == 1, "R4: one pass did not stick");
    CHECK(llama_get_loop_passes(c.ctx) == 1, "R4: refused counts must not alter the pass count");

    // the slots are reserved by the loader and the graph now runs the trunk that many times, so every
    // count inside the reserved space is accepted and sticks; above it the setter still refuses with
    // the reason rather than clamping to 1 behind the caller's back, and a refused change leaves the
    // count where it was.
    for (int T = file_count; T <= max_passes; ++T) {
        g_log.clear();
        CHECK(llama_set_loop_passes(c.ctx, (uint32_t) T), "R4: T=%d must be accepted: the graph runs the trunk", T);
        CHECK(llama_get_loop_passes(c.ctx) == (uint32_t) T, "R4: T=%d: the count did not stick", T);
    }
    g_log.clear();
    CHECK(!llama_set_loop_passes(c.ctx, (uint32_t) (max_passes + 1)),
          "R4: a count above the reserved space must still be refused");
    CHECK(refused("outside the 1..8 this model reserved"), "R4: the refusal must name the reserve, said: %s",
          g_log.c_str());
    CHECK(llama_get_loop_passes(c.ctx) == (uint32_t) max_passes,
          "R4: a refused change must not alter the pass count");
    CHECK(llama_set_loop_passes(c.ctx, 1), "R4: returning to one pass must be accepted");
    // the MTP block sits behind the slot space and an MTP graph reads it there; the trunk graph of a
    // single pass hides the slots, which must not move the head's row out of reach. The head itself
    // only exists when the caller asks for it (llama_model_params.load_mtp), as for any qwen4exp.
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 256;
        cp.n_batch   = 64;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
        g_log.clear();
        loaded mtp_model(model_path("loop") + ".gguf", -1, /* with_mtp = */ true);
        if (!mtp_model) {
            CHECK(false, "R4: loading the looped file with its MTP head failed: %s", g_log.c_str());
        }
        llama_context * cm = mtp_model ? llama_init_from_model(mtp_model.model, cp) : nullptr;
        CHECK(cm != nullptr, "R4: an MTP context on a looped file with its head loaded must be created: %s",
              g_log.c_str());
        if (cm) {
            // creating it is the check: an MTP graph is built at context creation and reads the head
            // at layers[n_layer()] of the slot numbering. Running one wants the drafter's batch with
            // hidden states (llm_graph_input_embd_h), which is the spec-decode path, not this patch.
            llama_free(cm);
        }
    }

    // an unlooped model has no pass count at all
    {
        loaded base(std::string(model_path("loop")) + ".base.gguf");
        ctxed cbs(base.model);
        if (!base || !cbs) {
            CHECK(false, "R4: the base model or its context failed");
        } else {
            CHECK(llama_get_loop_passes(cbs.ctx) == 0, "R4: an unlooped context reports 0 passes");
            CHECK(!llama_set_loop_passes(cbs.ctx, 1), "R4: setting passes on an unlooped model must be refused");
        }
    }
}

static void test_r6_loader() {
    printf("R6: the loader's contract\n");

    {
        loaded loop(model_path("loop") + ".gguf");
        CHECK((bool) loop, "R6: the loop model must load: %s", g_log.c_str());
        // an artifact of the reference adapter: cd_omega 0, cd_ref absent from the file or "first"
        CHECK(llama_model_loop_cd_omega(loop.model) == 0.0f, "R6: cd_omega must reach the model, got %g",
              (double) llama_model_loop_cd_omega(loop.model));
        CHECK(llama_model_loop_cd_ref(loop.model) == 0, "R6: cd_ref 'first' must be 0, got %d",
              (int) llama_model_loop_cd_ref(loop.model));
    }
    {
        // the v3 artifact's own setting: cd_ref "prev" with a nonzero omega loads, and the values are
        // where the graph and the CD arm can read them. The math and its inertness are the LoopCD patches'.
        loaded m(model_path("cdprev") + ".gguf");
        CHECK((bool) m, "R6: cd_ref=prev with cd_omega=0.15 must load, refused: %s", g_log.c_str());
        if (m) {
            CHECK(llama_model_loop_cd_ref(m.model) == 1, "R6: cd_ref 'prev' must reach the model as 1, got %d",
                  (int) llama_model_loop_cd_ref(m.model));
            CHECK(llama_model_loop_cd_omega(m.model) == 0.15f, "R6: cd_omega must reach the model, got %g",
                  (double) llama_model_loop_cd_omega(m.model));
        }
    }
    {
        // D1: the ranks come from their own keys, they reach the model, and the LoRA width is never
        // taken from loop.gate_rank (0137's gate_rank is the rank of the loop's gate projections)
        loaded m(model_path("loop") + ".gguf");
        CHECK((bool) m, "R6: the converter's key set must load: %s", g_log.c_str());
        if (m) {
            CHECK(llama_model_loop_entry_rank(m.model) == 128, "R6: entry_rank must reach the model, got %u",
                  llama_model_loop_entry_rank(m.model));
            CHECK(llama_model_loop_mixer_rank(m.model) == 128, "R6: mixer_rank must reach the model, got %u",
                  llama_model_loop_mixer_rank(m.model));
            CHECK(llama_model_loop_lora_rank(m.model) == 16, "R6: lora_rank must reach the model, got %u",
                  llama_model_loop_lora_rank(m.model));
        }
    }
    {
        // the generation that names only loop.gate_rank loads through the fallback, and stays stock at
        // T=1: the file's entry and mixer tensors are 128 wide while its LoRA leaves are 16, so a
        // loader that read gate_rank for the LoRAs would refuse it and one that ignored it could not
        // find the entry width at all
        loaded m(model_path("legacy") + ".gguf");
        CHECK((bool) m, "R6: a file with only loop.gate_rank must load: %s", g_log.c_str());
        if (m) {
            CHECK(llama_model_loop_entry_rank(m.model) == 128, "R6: the fallback must give entry_rank 128, got %u",
                  llama_model_loop_entry_rank(m.model));
            CHECK(llama_model_loop_mixer_rank(m.model) == 128, "R6: the fallback must give mixer_rank 128, got %u",
                  llama_model_loop_mixer_rank(m.model));
            CHECK(llama_model_loop_lora_rank(m.model) == 16, "R6: lora_rank is not gate_rank, got %u",
                  llama_model_loop_lora_rank(m.model));
        }
        check_stock_identity("legacy");
    }
    {
        // the v4 recipe's case: entry and mixer widths differ, each tensor answers to its own key
        loaded m(model_path("splitranks") + ".gguf");
        CHECK((bool) m, "R6: entry_rank != mixer_rank must load, refused: %s", g_log.c_str());
        if (m) {
            CHECK(llama_model_loop_entry_rank(m.model) == 128, "R6: split entry_rank got %u",
                  llama_model_loop_entry_rank(m.model));
            CHECK(llama_model_loop_mixer_rank(m.model) == 64, "R6: split mixer_rank got %u",
                  llama_model_loop_mixer_rank(m.model));
        }
    }
    {
        loaded m(model_path("noranks") + ".gguf");
        CHECK(!m, "R6: a file with no entry width at all must be refused");
        CHECK(refused("no entry width"), "R6: the refusal must name the keys it looked for, said: %s",
              g_log.c_str());
    }
    {
        loaded m(model_path("badentryrank") + ".gguf");
        CHECK(!m, "R6: an entry_rank that disagrees with entry_a must be refused");
        CHECK(refused("entry_a"), "R6: the refusal must name the tensor, said: %s", g_log.c_str());
    }
    {
        loaded m(model_path("badmixerrank") + ".gguf");
        CHECK(!m, "R6: a mixer_rank that disagrees with mix_a must be refused");
        CHECK(refused("mix_a"), "R6: the refusal must name the tensor, said: %s", g_log.c_str());
    }
    {
        loaded base(model_path("loop") + ".base.gguf");
        if (base) {
            CHECK(llama_model_loop_passes_max(base.model) == 0, "R6: an unlooped model has no pass ceiling");
            CHECK(llama_model_loop_cd_ref(base.model) == 0 && llama_model_loop_cd_omega(base.model) == 0.0f,
                  "R6: an unlooped model has no LoopCD knobs");
        }
    }
    {
        loaded m(model_path("nokeys") + ".gguf");
        CHECK(!m, "R6: loop metadata must be required");
        CHECK(refused("key not found"), "R6: the refusal must say a key is missing, said: %s", g_log.c_str());
    }
    {
        loaded m(model_path("notensor") + ".gguf");
        CHECK(!m, "R6: the loop tensors must be required");
    }
    for (const char * tag : { "badcount", "badstart", "badcoda", "badrank", "badalpha", "badhc", "overlap" }) {
        loaded m(model_path(tag) + ".gguf");
        CHECK(!m, "R6: inconsistent metadata (%s) must be refused", tag);
    }
    {
        // the surviving half of the coda rule: a coda LARGER than the range behind the core cannot be
        // run, and the refusal says which two numbers disagree. A SMALLER one is the shipped shape and
        // loads - R12.
        loaded m(model_path("badcoda") + ".gguf");
        CHECK(!m, "R6: a coda over the post-core range must be refused");
        CHECK(refused("loop.coda_lora_layers"), "R6: the coda refusal must name the key, said: %s", g_log.c_str());
    }
    {
        loaded m(model_path("badcd") + ".gguf");
        CHECK(!m, "R6: cd_omega outside 0..1 must be refused");
        CHECK(refused("loop.cd_omega"), "R6: the omega refusal must name the key, said: %s", g_log.c_str());
    }
    {
        loaded m(model_path("badcdref") + ".gguf");
        CHECK(!m, "R6: a cd_ref outside first/prev/absent must be refused");
        CHECK(refused("loop.cd_ref"), "R6: the cd_ref refusal must name the key, said: %s", g_log.c_str());
    }
    {
        // the v3 file's dflash_bridges tensors are dropped: an unknown loop tensor is skipped
        loaded m(model_path("dflash") + ".gguf");
        CHECK((bool) m, "R6: unknown loop.dflash tensors must be skipped, not refused: %s", g_log.c_str());
    }
}

// ---- R3, R5, R7, R8, R9: the looped graph ---------------------------------------------------

// +0.0 and -0.0 are the same number; every other bit has to match. The zero-adapter check demands
// bit-identity, and that is what a correct graph delivers: each gate factor is an exact zero, so
// each injected term is +-0.0f, and x + -0.0f == x holds except for the sign of a zero.
static bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!(a[i] == b[i])) {
            return false;
        }
    }
    return true;
}

static size_t n_diff(const std::vector<float> & a, const std::vector<float> & b) {
    size_t d = a.size() != b.size() ? 1 : 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        d += (a[i] == b[i]) ? 0 : 1;
    }
    return d;
}

static size_t first_diff(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        if (!(a[i] == b[i])) {
            return i;
        }
    }
    return a.size() != b.size() ? n : (size_t) -1;
}

static bool all_finite(const std::vector<float> & a) {
    if (a.empty()) {
        return false;
    }
    for (const float x : a) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// R3: a zero adapter is no adapter. This is the one file whose gate vectors and whose LoRA B
// matrices are all zero, which is the reference's own short-circuit (loop_math.py multiplies every
// injection by a gate, and a LoRA with B == 0 does not exist). So at any pass count the forward has
// to be the unlooped model's, to the bit. That is the check that the entry and the mixers read the
// *state* and are wired in the right places: a graph that anchors the workspace on an empty tensor,
// a mixer that runs with m_prev == x instead of the previous pass's exit, a LoRA folded into a
// quantised weight, a coda that skips its adapter - all of them move a logit here. Per pass, not per
// token: the comparison is over the whole vocabulary of the last position.
static void test_r3_zero_adapter() {
    printf("R3: a zero adapter leaves the forward alone at every pass count\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded zero(model_path("zeroadapter") + ".gguf", max_passes);
    if (!base || !zero) {
        CHECK(false, "R3: loading the base (%d) or the zero-adapter model (%d) failed", (bool) base, (bool) zero);
        return;
    }
    ctxed cb(base.model), zl(zero.model);
    if (!cb || !zl) {
        CHECK(false, "R3: context creation failed");
        return;
    }

    const std::vector<llama_token> tok = tokenize(base.model, "the quick brown fox jumps over the lazy dog");
    const std::vector<float> ref = logits(cb.ctx, base.model, tok);
    CHECK(all_finite(ref), "R3: the unlooped reference forward is not finite");
    CHECK(llama_get_loop_passes(zl.ctx) == 1, "R3: a fresh loop context runs %d passes, not 1",
          llama_get_loop_passes(zl.ctx));

    for (int t = 1; t <= max_passes; t++) {
        CHECK(llama_set_loop_passes(zl.ctx, t), "R3: T=%d is refused although the file reserves %d", t, max_passes);
        llama_memory_seq_rm(llama_get_memory(zl.ctx), 0, 0, -1);
        const std::vector<float> l = logits(zl.ctx, zero.model, tok);
        CHECK(all_finite(l), "R3: T=%d of the zero-adapter file is not finite", t);
        const size_t d = first_diff(ref, l);
        CHECK(d == (size_t) -1,
              "R3: T=%d of the zero-adapter file differs from the unlooped model: %zu logits, first at %zu (%g vs %g)",
              t, n_diff(ref, l), d, d == (size_t) -1 ? 0.0 : (double) ref[d], d == (size_t) -1 ? 0.0 : (double) l[d]);
    }
}

// R5: the adapter is live, and the pass index reaches it. Equality of T=1, T=2 and T=3 says nothing
// about depth - it is exactly what a graph that recomputes the same pass-0 numbers produces. pass 0
// is still identity (SPEC §2: the file's state is the pass-0 core exit, so the first pass runs the
// blocks unchanged), hence T=1 equals the unlooped model and T=2 does not.
static void test_r5_adapter_is_live() {
    printf("R5: a live adapter changes the forward, and changes it again with every pass\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded full(model_path("fulladapter") + ".gguf", max_passes);
    if (!base || !full) {
        CHECK(false, "R5: loading the base (%d) or the full-adapter model (%d) failed", (bool) base, (bool) full);
        return;
    }
    ctxed cb(base.model), fl(full.model);
    if (!cb || !fl) {
        CHECK(false, "R5: context creation failed");
        return;
    }

    const std::vector<llama_token> tok = tokenize(base.model, "the quick brown fox jumps over the lazy dog");
    const std::vector<float> ref = logits(cb.ctx, base.model, tok);
    CHECK(all_finite(ref), "R5: the unlooped reference forward is not finite");

    std::vector<float> prev;
    for (int t = 1; t <= 4; t++) {
        CHECK(llama_set_loop_passes(fl.ctx, t), "R5: T=%d is refused", t);
        llama_memory_seq_rm(llama_get_memory(fl.ctx), 0, 0, -1);
        const std::vector<float> l = logits(fl.ctx, full.model, tok);
        CHECK(all_finite(l), "R5: T=%d is not finite", t);
        if (t == 1) {
            CHECK(bits_equal(ref, l), "R5: T=1 of the live-adapter file differs from the unlooped model (%zu logits)",
                  n_diff(ref, l));
        } else {
            CHECK(!bits_equal(ref, l),
                  "R5: T=%d equals the unlooped model - the extra passes do nothing, which is the 0.5.1 failure", t);
            CHECK(!bits_equal(prev, l), "R5: T=%d equals T=%d - the pass index does not reach the gates", t, t - 1);
            CHECK(n_diff(prev, l) > 1, "R5: T=%d differs from T=%d in %zu logits only - the injection barely reaches"
                                       " the block", t, t - 1, n_diff(prev, l));
        }
        prev = l;
    }
}

// R7: positions belong to the token, not to the pass. The 0.5.1 measurement is 1673 tokens per
// position across 6 passes; a graph that advanced the sequence per pass would put the last pass at
// 6x the position, and the RoPE cache, the causal mask and the slot count would follow.
static void test_r7_positions() {
    printf("R7: positions follow tokens, not passes\n");

    loaded full(model_path("fulladapter") + ".gguf", max_passes);
    if (!full) {
        CHECK(false, "R7: loading the model failed");
        return;
    }
    ctxed cl(full.model);
    if (!cl) {
        CHECK(false, "R7: context creation failed");
        return;
    }
    const llama_memory_t mem = llama_get_memory(cl.ctx);

    const std::vector<llama_token> tok = tokenize(full.model, "the quick brown fox jumps over the lazy dog");
    // the attention cache of a hybrid memory is not reachable on its own - seq_pos_min takes the max
    // over the recurrent part too, which counts tokens, not positions - so what is checked is that
    // the position the sequence ends on is the token's own, and that it is the same position at
    // every pass count. A graph that advanced the sequence per pass would move both.
    llama_pos ref_pos = -1;
    for (const int t : { 1, 2, 5, 8 }) {
        CHECK(llama_set_loop_passes(cl.ctx, t), "R7: T=%d is refused", t);
        llama_memory_seq_rm(mem, 0, 0, -1);
        if (llama_decode(cl.ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int32_t) tok.size())) != 0) {
            CHECK(false, "R7: decode at T=%d failed", t);
            continue;
        }
        const llama_pos p = llama_memory_seq_pos_max(mem, 0);
        CHECK(p == (llama_pos) tok.size() - 1,
              "R7: T=%d ends the 10-token prompt at position %d, expected %d", t, (int) p, (int) tok.size() - 1);
        if (t == 1) {
            ref_pos = p;
        } else {
            CHECK(p == ref_pos, "R7: T=%d ends at position %d, the unlooped run ends at %d", t, (int) p, (int) ref_pos);
        }
        // and one more token continues at the next position - not at the next pass
        llama_token next = tok[0];
        if (llama_decode(cl.ctx, llama_batch_get_one(&next, 1)) != 0) {
            CHECK(false, "R7: continuation decode at T=%d failed", t);
            continue;
        }
        CHECK(llama_memory_seq_pos_max(mem, 0) == p + 1, "R7: T=%d continued at position %d, expected %d", t,
              (int) llama_memory_seq_pos_max(mem, 0), (int) p + 1);
    }
}

// The drafter, driven the way common/speculative.cpp drives a real one: the trunk publishes its
// nextn state, every draft row carries that state through llama_batch_ext_set_embd_state, and the
// MTP graph reads it as h_nextn. It runs in a forked child because a broken drafter aborts: the
// child reports one status per defect it saw, so a routing bug reads as a number and not as a dead
// test binary.
//
//   0 the drafter ran and its answer is the drafter's
//   3/4/6/7/8 the file, the MTP context, the trunk decode or the published state failed
//  20 the draft logits do not depend on the state they were fed - the context did not build an MTP
//     graph, it built something that reads token ids and ignores embd_state
//  21 the draft logits are the trunk's own logits at the same pass count - the MTP context runs the
//     trunk graph and never the head
//  22 the drafter produced no logits

// A child of this test does not run in a fork of the parent. The parent has loaded models by the time it
// reaches R8, which starts the ggml thread pool; a fork inherits the locks those threads hold, and the
// child of such a fork waits on them forever - the drafter child of 0423 stalled in a futex wait 0.07 s
// into its life and never came back, which is visible here and not in a single-threaded run. So the
// child is the test binary, started again with QWEN4EXP_LOOP_CHILD naming its role: a process that
// reaches the engine with no other thread and no inherited lock.
static std::string self_exe() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return n > 0 ? std::string(buf, (size_t) n) : std::string();
}

static int run_role(const std::string & role, const std::vector<std::pair<std::string, std::string> > & env) {
    std::string cmd = "QWEN4EXP_LOOP_CHILD='" + role + "'";
    for (size_t i = 0; i < env.size(); i++) {
        cmd += " " + env[i].first + "='" + env[i].second + "'";
    }
    cmd += " '" + self_exe() + "' > /dev/null 2>&1";
    const int st = std::system(cmd.c_str());
    if (st == -1) {
        return -1;
    }
    if (WIFSIGNALED(st)) {
        return 100 + WTERMSIG(st);   // 106 = SIGABRT, what GGML_ABORT ends with
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int mtp_role(void) {
    const std::string path    = getenv("QWEN4EXP_LOOP_MTP_PATH") ? getenv("QWEN4EXP_LOOP_MTP_PATH") : "";
    const int         passes  = getenv("QWEN4EXP_LOOP_MTP_PASSES") ? atoi(getenv("QWEN4EXP_LOOP_MTP_PASSES")) : 0;
    const std::string childlog = "/tmp/qwen4exp-loop-mtp-child-" + std::to_string(passes) + ".log";
    const std::string reserve = std::to_string(max_passes);  // the reserve and not the pass count: a
                                                              // reserve under loop.count refuses the
                                                              // file (R4); the count is set on the ctx
    {
        freopen(childlog.c_str(), "w", stderr);
        llama_log_set(nullptr, nullptr);
        setenv("LLAMA_QWEN4EXP_LOOP_PASSES", reserve.c_str(), 1);
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 0;
        // the drafter's weights exist only if the caller asked for them at load (nextn_flags ORs
        // TENSOR_SKIP while load_mtp is false); without them graph_mtp aborts on the missing eh_proj
        p.load_mtp = true;
        llama_model * m = llama_model_load_from_file(path.c_str(), p);
        if (!m) {
            return 3;
        }
        // the tokens are the trunk's own: the vocab of a loop file is its base's vocab, so this is the
        // batch the parent held, read from the model the role actually runs
        const std::vector<llama_token> tok = tokenize(m, "the quick brown fox jumps over the lazy dog");
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 1;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;

        // the trunk at the asked pass count, with the drafter's tap published
        llama_context * c_trunk = llama_init_from_model(m, cp);
        if (!c_trunk || !llama_set_loop_passes(c_trunk, (uint32_t) passes)) {
            return 6;
        }
        llama_set_embeddings_nextn(c_trunk, true, false);
        if (llama_decode(c_trunk, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                      (int32_t) tok.size())) != 0) {
            return 7;
        }
        const float * h = llama_get_embeddings_nextn(c_trunk);
        if (!h) {
            return 8;   // the trunk published no nextn state: the tap is not there
        }
        // qwen4exp taps the hc-wide stream, so one row is n_embd_out() = hc * n_embd wide
        const int64_t n_state = llama_model_n_embd_out(m);   // hc-wide: qwen4exp taps the stream before
                                                              // the head mixer, at n_embd*hc per token
        std::vector<float> state(h, h + (size_t) tok.size() * n_state);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
        const float * lp  = llama_get_logits(c_trunk);
        std::vector<float> trunk_logits(lp ? lp : nullptr, lp ? lp + n_vocab : nullptr);

        // the drafter: its own context on the same model, the state rows from the trunk, one forward.
        // a fresh context per run - a drafter context's memory holds the rows of its own reserve, and
        // the engine wants every batch to start past what the memory already keeps
        // (llama-batch.cpp: check_batch_positions); one context per draft is also what a real draft
        // loop is: one state, one forward, the rows gone.
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        const auto draft = [&](const std::vector<float> & s) {
            std::vector<float> out;
            llama_context * c = llama_init_from_model(m, cp);
            if (!c || !llama_set_loop_passes(c, (uint32_t) passes)) {
                _exit(4);   // inside the draft lambda: the exit code is the role's, not a value
            }
            llama_batch_ext * b = llama_batch_ext_init(c);
            bool ok = b != nullptr;
            for (size_t i = 0; ok && i < tok.size(); i++) {
                const int32_t idx = llama_batch_ext_add_token(b, 0, tok[i]);
                // no explicit positions: an ext batch continues from the memory it writes to (the same
                // way common/speculative.cpp drives a drafter), so the batch starts past the reserve
                ok = idx >= 0
                     && llama_batch_ext_set_output_logits(b, idx, true)
                     && llama_batch_ext_set_embd_state(b, idx, { s.data() + i * n_state, 1, (size_t) n_state });
            }
            if (ok) {
                ok = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b) == 0 && llama_get_logits(c) != nullptr;
            }
            if (ok) {
                const float * l = llama_get_logits(c);
                if (!l) {
                    ok = false;
                } else {
                    out.assign(l, l + n_vocab);
                }
            }
            if (b) {
                llama_batch_ext_free(b);
            }
            llama_free(c);
            if (!ok) {
                out.clear();
            }
            return out;
        };

        const std::vector<float> d_live = draft(state);
        if (d_live.empty()) {
            return 22;
        }
        // the same batch with a state of zeros: an MTP graph mixes that state into the head's input
        // (eh_proj on [e_norm | h_norm]), so its answer has to move
        const std::vector<float> d_zero(state.size(), 0.0f);
        const std::vector<float> d_alt = draft(d_zero);
        if (d_alt.empty() || bits_equal(d_live, d_alt)) {
            return 20;
        }
        // and the answer is the head's, not the trunk's: with the same tokens and the same pass count
        // a trunk graph would repeat what the trunk already said
        if (bits_equal(d_live, trunk_logits)) {
            return 21;
        }

        llama_free(c_trunk);
        llama_model_free(m);
        return 0;
    }
}

static int mtp_child(const std::string & path, int passes) {
    return run_role("mtp", {{"QWEN4EXP_LOOP_MTP_PATH", path},
                            {"QWEN4EXP_LOOP_MTP_PASSES", std::to_string(passes)}});
}

// the last n lines of a file, for a child's abort text
static std::string tail_file(const char * path, int n) {
    std::ifstream f(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) {
        lines.push_back(line);
    }
    std::string out;
    for (size_t i = lines.size() > (size_t) n ? lines.size() - n : 0; i < lines.size(); i++) {
        out += "\n    " + lines[i];
    }
    return out;
}

// R8: the MTP head beside the loop. R2 covers n_layer_nextn == 0; this is the other half of the
// contract - the block is there, the caller loads it, the looped graph still builds and runs at every
// pass count with T=1 the unlooped forward, and the drafter is fed from and answers as a head. The
// three claims that a context creation cannot make are checked where they are visible: the tap at
// llama_get_embeddings_nextn, and the head by driving its graph with a batch that carries the state.
static void test_r8_mtp_head() {
    printf("R8: the loop builds and runs with an MTP head loaded\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded full(model_path("fulladapter") + ".gguf", max_passes, true);
    if (!base || !full) {
        CHECK(false, "R8: loading the base (%d) or the MTP model (%d) failed", (bool) base, (bool) full);
        return;
    }
    CHECK(llama_model_n_layer_nextn(full.model) == 1, "R8: the MTP block was loaded but n_layer_nextn is %d",
          llama_model_n_layer_nextn(full.model));

    ctxed cb(base.model), fl(full.model);
    if (!cb || !fl) {
        CHECK(false, "R8: context creation failed");
        return;
    }
    const std::vector<llama_token> tok = tokenize(base.model, "the quick brown fox jumps over the lazy dog");
    const std::vector<float> ref = logits(cb.ctx, base.model, tok);

    CHECK(llama_set_loop_passes(fl.ctx, 1), "R8: T=1 refused with an MTP head loaded");
    llama_memory_seq_rm(llama_get_memory(fl.ctx), 0, 0, -1);
    const std::vector<float> t1 = logits(fl.ctx, full.model, tok);
    CHECK(bits_equal(ref, t1), "R8: T=1 with the MTP head loaded differs from the unlooped model (%zu logits)",
          n_diff(ref, t1));

    CHECK(llama_set_loop_passes(fl.ctx, 3), "R8: T=3 refused with an MTP head loaded");
    llama_memory_seq_rm(llama_get_memory(fl.ctx), 0, 0, -1);
    const std::vector<float> t3 = logits(fl.ctx, full.model, tok);
    CHECK(all_finite(t3), "R8: T=3 with an MTP head is not finite");
    CHECK(!bits_equal(t1, t3), "R8: T=3 with an MTP head equals T=1 - the loop stops before the head");

    // the tap is the LAST pass's exit and not a pass that stands still: pass 0 of a live adapter runs
    // the file's blocks unchanged, so a tap that does not move between T=1 and T=3 is read from a pass
    // the loop did not reach. Checked on the published state, not on a claim in the builder.
    std::vector<float> tap1, tap3;
    for (const int t : { 1, 3 }) {
        const int st = mtp_child(model_path("fulladapter") + ".gguf", t);
        CHECK(st == 0, "R8: the drafter at T=%d did not run (child status %d; 106 = it aborted, 111 = it "
              "crashed, 4 = an MTP context was refused, 20 = it ignored the state it was fed, 21 = it "
              "answered as the trunk, 22 = no logits) %s", t, st,
              tail_file(("/tmp/qwen4exp-loop-mtp-child-" + std::to_string(t) + ".log").c_str(), 14).c_str());
    }

    // the tap itself, read from the trunk that published it: pass 0 of a live adapter runs the file's
    // blocks unchanged, so a tap that does not move between T=1 and T=3 is read from a pass the loop
    // did not reach and not from the last core exit the head is specified to see
    for (const int t : { 1, 3 }) {
        llama_set_embeddings_nextn(fl.ctx, true, false);
        CHECK(llama_set_loop_passes(fl.ctx, (uint32_t) t), "R8: T=%d refused with the tap on", t);
        llama_memory_seq_rm(llama_get_memory(fl.ctx), 0, 0, -1);
        CHECK(!logits(fl.ctx, full.model, tok).empty(), "R8: the trunk did not run at T=%d with the tap on", t);
        const float * h = llama_get_embeddings_nextn(fl.ctx);
        CHECK(h != nullptr, "R8: the looped trunk published no nextn state at T=%d", t);
        if (!h) {
            continue;
        }
        const size_t n = tok.size() * (size_t) llama_model_n_embd_out(full.model);
        (t == 1 ? tap1 : tap3).assign(h, h + n);
        llama_set_embeddings_nextn(fl.ctx, false, false);
    }
    CHECK(!tap1.empty() && tap1.size() == tap3.size(), "R8: the trunk published no nextn state to compare");
    CHECK(!bits_equal(tap1, tap3), "R8: the drafter's tap is the same bits at T=1 and T=3 - the head reads "
          "a pass the loop does not reach, not the last core pass's exit (%zu of %zu)",
          n_diff(tap1, tap3), tap1.size());
}

// R9: the fused projection. The engine's attn_q is one [q | gate] tensor, interleaved per head
// (qwen4exp.cpp: create_tensor_qkv with n_embd_head_k*n_head*2, then build_check_qkv_shuffle with
// {nk*hd, nk*hd, 0, 0}). An adapter named self_attn.q_proj therefore either covers the whole fused
// tensor - which is what the artifact measures - or half of it, and the half is ambiguous: q half or
// a truncated fused one. The fixture writes the half to pin that the graph refuses it instead of
// guessing a layout, and the full width is what every other test loads.
static void test_r9_fused_orientation() {
    printf("R9: a q_proj adapter over half the fused projection is refused\n");

    loaded half(model_path("qprojhalf") + ".gguf");
    if (!half) {
        // refusing at load time is also a correct answer; the shape is knowable there
        printf("R9: the half-width file was refused by the loader (accepted answer)\n");
    } else {
        // otherwise the graph has to refuse it, and the context is where the graph is built
        ctxed ch(half.model);
        CHECK(!ch, "R9: a q_proj adapter of half the fused attn_q was accepted - the graph cannot tell a"
                   " q-half adapter from a truncated fused one, so it has to refuse");
        CHECK(!g_log.empty(), "R9: the refusal of the half-width adapter carried no reason (%s)", g_log.c_str());
    }

    loaded full(model_path("loop") + ".gguf", max_passes);
    if (!full) {
        CHECK(false, "R9: loading the fused-width file failed");
        return;
    }
    ctxed cl(full.model);
    if (!cl) {
        CHECK(false, "R9: context creation failed");
        return;
    }
    CHECK(llama_set_loop_passes(cl.ctx, 2),
          "R9: T=2 refused on the file whose q_proj adapter covers the fused attn_q");
}

//
// LoopCD-Hidden and its numerical rails. C1 is SPEC §8 R5 at the logits, C2 the rails' domain
// and their inert defaults, C3 the mode matrix and the reference formula itself.
//

// one decode at a given pass count, on a context whose state is wiped first: the CD block reads the
// passes, so an arm must not inherit what the previous arm left in the slots
static std::vector<float> run_pass(llama_context * ctx, llama_model * model,
                                   const std::vector<llama_token> & tok, int t) {
    if (!llama_set_loop_passes(ctx, t)) {
        return {};
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, -1);
    return logits(ctx, model, tok);
}

// C1 (SPEC §8 R5): the shipped artifact carries loop.cd_omega 0.0, and then the block may not be a
// second graph. The arm that does not build it at all (loop.cd_ref "absent", which is the loader's
// documented "no cross-pass term") is the yardstick: omega 0 has to be that, to the bit, at every
// pass count. With omega above 0 the same comparison turns around: the block has to move the answer,
// and the two reference steps have to differ exactly where the passes make them differ.
static void test_c1_cd_inertness() {
    printf("C1: LoopCD at omega 0 is the graph without LoopCD, to the bit\n");

    loaded base   (model_path("loop") + ".base.gguf");
    loaded off    (model_path("cd_off") + ".gguf", max_passes);      // omega 0,   ref first
    loaded offprev(model_path("cd_offprev") + ".gguf", max_passes);  // omega 0,   ref prev
    loaded none   (model_path("cd_none") + ".gguf", max_passes);     // omega .15, ref absent
    loaded first  (model_path("cd_first") + ".gguf", max_passes);    // omega .15, ref first
    loaded prev   (model_path("cd_prev") + ".gguf", max_passes);     // omega .15, ref prev
    if (!base || !off || !offprev || !none || !first || !prev) {
        CHECK(false, "C1: a LoopCD fixture failed to load (%d %d %d %d %d %d)",
              (bool) base, (bool) off, (bool) offprev, (bool) none, (bool) first, (bool) prev);
        return;
    }
    ctxed cbase(base.model), coff(off.model), coffprev(offprev.model), cnone(none.model),
          cfirst(first.model), cprev(prev.model);
    if (!cbase || !coff || !coffprev || !cnone || !cfirst || !cprev) {
        CHECK(false, "C1: a LoopCD context failed to build");
        return;
    }
    const std::vector<llama_token> tok = tokenize(base.model, "the quick brown fox jumps over the lazy dog");

    // the pass 0 file's own answer is the unlooped model's (R1, R5); LoopCD sits behind the last pass
    // of the loop, and the reference returns before it for a single pass (modeling:1093-1094).
    const std::vector<float> l1_stock = logits(cbase.ctx, base.model, tok);
    CHECK(all_finite(l1_stock), "C1: the stock forward is not finite");
    for (int t = 1; t <= 4; t++) {
        const std::vector<float> l_off  = run_pass(coff.ctx, off.model, tok, t);
        const std::vector<float> l_offp = run_pass(coffprev.ctx, offprev.model, tok, t);
        const std::vector<float> l_none = run_pass(cnone.ctx, none.model, tok, t);
        CHECK(all_finite(l_off) && all_finite(l_offp) && all_finite(l_none), "C1: T=%d is not finite", t);
        CHECK(bits_equal(l_off, l_offp),
              "C1: T=%d: at omega 0 the reference step still moves the logits (%zu of %zu) - the inertness "
              "is not omega's alone", t, n_diff(l_off, l_offp), l_off.size());
        CHECK(bits_equal(l_off, l_none),
              "C1: T=%d: omega 0 differs from the file that runs no block at all (%zu of %zu) - the inert "
              "path builds work and throws it away instead of returning the stream", t,
              n_diff(l_off, l_none), l_off.size());
    }

    for (const char * what : { "cd_first", "cd_prev", "cd_none" }) {
        loaded m(model_path(what) + ".gguf", max_passes);
        ctxed  c(m.model);
        if (!m || !c) { CHECK(false, "C1: %s did not load", what); continue; }
        CHECK(bits_equal(l1_stock, run_pass(c.ctx, m.model, tok, 1)),
              "C1: T=1 of %s is not the stock forward: the block is built for one pass, where the "
              "reference returns before it", what);
    }

    // and the block is real: at omega 0.15 the answer moves, and the step it reads is observable from
    // the third pass on. T=2 cannot see it - pass 0 is both the first and the penultimate core exit,
    // which is why the reference's m_penult starts at m0 (modeling:1103-1104).
    const std::vector<float> l_off2 = run_pass(coff.ctx, off.model, tok, 2);
    const std::vector<float> l_fst2 = run_pass(cfirst.ctx, first.model, tok, 2);
    const std::vector<float> l_prv2 = run_pass(cprev.ctx, prev.model, tok, 2);
    CHECK(all_finite(l_fst2) && all_finite(l_prv2), "C1: T=2 with the block on is not finite");
    CHECK(!bits_equal(l_off2, l_fst2) && n_diff(l_off2, l_fst2) > 1,
          "C1: T=2: omega 0.15 changes %zu logits - the block does not run", n_diff(l_off2, l_fst2));
    CHECK(bits_equal(l_fst2, l_prv2),
          "C1: T=2: 'first' and 'prev' differ, but there is one extra pass and both read its exit (%zu)",
          n_diff(l_fst2, l_prv2));

    const std::vector<float> l_fst3 = run_pass(cfirst.ctx, first.model, tok, 3);
    const std::vector<float> l_prv3 = run_pass(cprev.ctx, prev.model, tok, 3);
    CHECK(all_finite(l_fst3) && all_finite(l_prv3), "C1: T=3 with the block on is not finite");
    CHECK(!bits_equal(l_fst3, l_prv3) && n_diff(l_fst3, l_prv3) > 1,
          "C1: T=3: the reference step makes no difference (%zu) - both arms read the same pass exit, so "
          "one of them is not reading pass 0 or pass 1", n_diff(l_fst3, l_prv3));

    // T=2 cannot be the test, because there the two names are the same tensor. At T=3 the
    // two live arms are checked against the inert one as well, which is the assertion that the block
    // reads a reference that CHANGES the answer rather than building a term it throws away; and the
    // reference has to move with the pass, or 'first' at T=4 is 'first' at T=3.
    const std::vector<float> l_off3  = run_pass(coff.ctx, off.model, tok, 3);
    const std::vector<float> l_fst4  = run_pass(cfirst.ctx, first.model, tok, 4);
    CHECK(!bits_equal(l_fst3, l_off3) && !bits_equal(l_prv3, l_off3),
          "C1: T=3: with omega 0.15 the answer equals the inert one - the block runs and is discarded");
    CHECK(!bits_equal(l_fst4, l_fst3),
          "C1: T=4 answers exactly like T=3 for 'first' (%zu of %zu) - the extra pass does not reach the "
          "block", n_diff(l_fst4, l_fst3), l_fst3.size());
}

// C2: the rails are numbers on the context, both off, and off is the graph without them. What "off"
// has to mean here is not "a branch that skips the work" only: a threshold wide enough to flag nothing
// has to land on the same bits as no threshold at all, because the reference's masked rms branch
// (loop_guards.py:310-317) is the plain one with an all-true mask (loop_guards.py:56-57).
static void test_c2_guard_rails() {
    printf("C2: the numerical rails default to off and move only what their formulas move\n");

    loaded first(model_path("cd_first") + ".gguf", max_passes);   // omega 0.15, ref first
    if (!first) { CHECK(false, "C2: the fixture did not load"); return; }
    ctxed c(first.model);
    if (!c) { CHECK(false, "C2: the context did not build"); return; }
    const std::vector<llama_token> tok = tokenize(first.model, "the quick brown fox jumps over the lazy dog");

    CHECK(llama_get_loop_cd_outlier_thresh(c.ctx) == 0.0f && llama_get_loop_riccati_rho_guard(c.ctx) == 0.0f,
          "C2: a fresh context does not carry both rails off (thresh %g rho %g)",
          (double) llama_get_loop_cd_outlier_thresh(c.ctx), (double) llama_get_loop_riccati_rho_guard(c.ctx));

    const std::vector<float> d2 = run_pass(c.ctx, first.model, tok, 2);
    CHECK(all_finite(d2), "C2: the unrailled forward is not finite");

    CHECK(llama_set_loop_guards(c.ctx, 0.0f, 0.0f), "C2: writing the defaults back was refused");
    CHECK(bits_equal(d2, run_pass(c.ctx, first.model, tok, 2)),
          "C2: setting both rails to 0 moves the logits - 0 is not off");

    // a threshold that flags no channel is the plain arithmetic, bit for bit: this is the masked rms
    // branch compared against the unmasked one, not a guard that was skipped
    CHECK(llama_set_loop_guards(c.ctx, 1e9f, 0.0f), "C2: 1e9 is outside the threshold's domain");
    const std::vector<float> wide = run_pass(c.ctx, first.model, tok, 2);
    CHECK(bits_equal(d2, wide),
          "C2: a threshold that flags nothing still changes the answer (%zu of %zu) - the masked rms sums "
          "are not the plain ones with an all-true mask", n_diff(d2, wide), d2.size());

    // now a threshold that does flag: on a fixture stream the rms of the hc-wide block is order 1 and
    // 0.5 times it is crossed by real channels, so the rail has work to do
    CHECK(llama_set_loop_guards(c.ctx, 0.5f, 0.0f), "C2: 0.5 is outside the threshold's domain");
    const std::vector<float> o2 = run_pass(c.ctx, first.model, tok, 2);
    CHECK(all_finite(o2), "C2: the outlier rail does not keep the logits finite");
    CHECK(!bits_equal(d2, o2) && n_diff(d2, o2) > 1,
          "C2: loop_cd_outlier_thresh 0.5 changes %zu logits - the rail does not reach the block",
          n_diff(d2, o2));
    CHECK(llama_set_loop_guards(c.ctx, 0.0f, 0.0f), "C2: switching the rail off was refused");
    CHECK(bits_equal(d2, run_pass(c.ctx, first.model, tok, 2)),
          "C2: switching the outlier rail off again does not give the unrailled bits back - the rail holds "
          "state across decodes");

    // the damper leaves pass 0 and the first extra passes alone: its own early return is
    // pass_idx < min_pass_idx with min_pass_idx 3, and the model calls it only from p >= 3
    // (loop_guards.py:402, modeling:1142). Up to and including T=3 no pass 3 exists.
    for (int t = 2; t <= 3; t++) {
        const std::vector<float> b = run_pass(c.ctx, first.model, tok, t);
        CHECK(llama_set_loop_guards(c.ctx, 0.0f, 0.58f), "C2: rho 0.58 is outside the damper's domain");
        CHECK(bits_equal(b, run_pass(c.ctx, first.model, tok, t)),
              "C2: riccati_rho_guard fires at T=%d, where there is no pass 3 to damp (%zu)",
              t, n_diff(b, run_pass(c.ctx, first.model, tok, t)));
        CHECK(llama_set_loop_guards(c.ctx, 0.0f, 0.0f), "C2: switching the damper off was refused");
    }

    // T=4 runs pass 3, and a bound of 0.05 is one a live loop does not already satisfy: the step of a
    // pass that is converging is not 20 times smaller than the one before it
    const std::vector<float> b4 = run_pass(c.ctx, first.model, tok, 4);
    CHECK(llama_set_loop_guards(c.ctx, 0.0f, 0.05f), "C2: rho 0.05 is outside the damper's domain");
    const std::vector<float> r4 = run_pass(c.ctx, first.model, tok, 4);
    CHECK(all_finite(r4), "C2: the damper does not keep the logits finite");
    CHECK(!bits_equal(b4, r4) && n_diff(b4, r4) > 1,
          "C2: riccati_rho_guard 0.05 at T=4 changes %zu logits - the damper is not in the pass loop",
          n_diff(b4, r4));

    // the domains, refused with a reason and without touching what was in force
    g_log.clear();
    CHECK(!llama_set_loop_guards(c.ctx, -1.0f, 0.0f), "C2: a negative outlier threshold was accepted");
    CHECK(refused("loop_cd_outlier_thresh"), "C2: the negative threshold was refused without naming it");
    CHECK(!llama_set_loop_guards(c.ctx, std::nanf(""), 0.0f), "C2: a NaN threshold was accepted");
    CHECK(!llama_set_loop_guards(c.ctx, 0.0f, -0.5f), "C2: a negative rho was accepted");
    CHECK(refused("riccati_rho_guard"), "C2: the negative rho was refused without naming it");
    CHECK(!llama_set_loop_guards(c.ctx, 0.0f, 0.618034f),
          "C2: rho at the bound itself was accepted; the reference requires rho < 0.618034");
    CHECK(!llama_set_loop_guards(c.ctx, 0.0f, 0.62f), "C2: rho above the bound was accepted");
    CHECK(!llama_set_loop_guards(c.ctx, 0.0f, std::nanf("")), "C2: a NaN rho was accepted");
    CHECK(llama_get_loop_cd_outlier_thresh(c.ctx) == 0.0f && llama_get_loop_riccati_rho_guard(c.ctx) == 0.05f,
          "C2: refused calls moved a rail (thresh %g rho %g)",
          (double) llama_get_loop_cd_outlier_thresh(c.ctx), (double) llama_get_loop_riccati_rho_guard(c.ctx));
    CHECK(bits_equal(r4, run_pass(c.ctx, first.model, tok, 4)),
          "C2: what the graph runs changed although every call above was refused");

    CHECK(llama_set_loop_guards(c.ctx, 8.0f, 0.61f), "C2: the reference pair (8, 0.61) was refused");
    CHECK(llama_get_loop_cd_outlier_thresh(c.ctx) == 8.0f && llama_get_loop_riccati_rho_guard(c.ctx) == 0.61f,
          "C2: the getters do not report the accepted pair");
    CHECK(all_finite(run_pass(c.ctx, first.model, tok, 4)), "C2: both rails on at once is not finite");
    CHECK(all_finite(run_pass(c.ctx, first.model, tok, 8)), "C2: both rails on at the reserve is not finite");
}

// the reference's arithmetic, per extent group, in double: detect_outlier_mask_fp32, then
// h_cd = mf + omega*where(keep, mf - rf, 0), then either rms_match_fp32 (loop_guards.py:33-39, the
// thresh == 0 branch it takes at loop_guards.py:307-308) or the masked sums (:310-317). This is the
// formula the graph builder has to land on; it is written here from the reference and not from the
// builder, so that a mistake in one does not agree with the same mistake in the other.
static std::vector<double> cd_expect(const std::vector<double> & mf, const std::vector<double> & rf,
                                     int64_t P, int64_t n_groups, double omega, bool match, double thresh,
                                     int64_t & n_flagged) {
    const double eps = LOOP_CD_RMS_EPS;
    std::vector<double> out(mf.size());

    n_flagged = 0;
    for (int64_t g = 0; g < n_groups; g++) {
        const int64_t b = g*P;
        double ms = 0.0;
        for (int64_t i = 0; i < P; i++) {
            ms += mf[b + i]*mf[b + i];
        }
        const double rms = std::sqrt(ms/(double) P + eps);

        std::vector<double> keep(P, 1.0);
        double cnt = (double) P;
        if (thresh > 0.0) {
            cnt = 0.0;
            for (int64_t i = 0; i < P; i++) {
                keep[i] = std::fabs(mf[b + i]) <= thresh*rms ? 1.0 : 0.0;
                if (keep[i] == 0.0) {
                    ++n_flagged;
                }
                cnt += keep[i];
            }
        }

        std::vector<double> h(P);
        for (int64_t i = 0; i < P; i++) {
            h[i] = mf[b + i] + omega*(keep[i] != 0.0 ? mf[b + i] - rf[b + i] : 0.0);
        }
        if (match) {
            if (thresh == 0.0) {
                double s = 0.0;
                for (int64_t i = 0; i < P; i++) {
                    s += h[i]*h[i];
                }
                const double sc = rms/std::sqrt(s/(double) P + eps);
                for (int64_t i = 0; i < P; i++) {
                    h[i] *= sc;
                }
            } else {
                const double cs    = cnt > 1.0 ? cnt : 1.0;
                double       srcms = 0.0, refms = 0.0;
                for (int64_t i = 0; i < P; i++) {
                    srcms += (h[i]*keep[i])*(h[i]*keep[i]);
                    refms += (mf[b + i]*keep[i])*(mf[b + i]*keep[i]);
                }
                const double scale = std::sqrt(refms/cs + eps)/std::sqrt(srcms/cs + eps);
                for (int64_t i = 0; i < P; i++) {
                    const double hs = cnt > 0.0 ? h[i]*scale : h[i];
                    out[b + i] = keep[i] != 0.0 ? hs : mf[b + i];
                }
                continue;
            }
        }
        for (int64_t i = 0; i < P; i++) {
            out[b + i] = h[i];
        }
    }
    return out;
}

// C3a: the mode matrix at the logits. rms_mode picks the extent the match runs over (loop_math.py:526-534
// - global keeps the flat tensor, per_stream reshapes to [..., hc, hidden]) and rms_match switches the
// renormalisation off (loop_math.py:535-536). Three files that differ only in those keys must give
// three answers, and a file that carries neither key must give the first one, because the engine's
// defaults are "global" and true.
static void test_c3_rms_modes() {
    printf("C3: the rms mode is a choice of extent, and a missing mode key is the default one\n");

    loaded glob  (model_path("cd_first") + ".gguf", max_passes);
    loaded strm  (model_path("cd_stream") + ".gguf", max_passes);
    loaded nomt  (model_path("cd_nomatch") + ".gguf", max_passes);
    loaded nokeys(model_path("cd_nomodekeys") + ".gguf", max_passes);
    loaded noref (model_path("cd_noref") + ".gguf", max_passes);
    loaded prev  (model_path("cd_prev") + ".gguf", max_passes);
    if (!glob || !strm || !nomt || !nokeys || !noref || !prev) {
        CHECK(false, "C3: a mode fixture failed to load");
        return;
    }
    ctxed cg(glob.model), cs(strm.model), cn(nomt.model), ck(nokeys.model), cr(noref.model), cp(prev.model);
    if (!cg || !cs || !cn || !ck || !cr || !cp) {
        CHECK(false, "C3: a mode context failed to build");
        return;
    }
    const std::vector<llama_token> tok = tokenize(glob.model, "the quick brown fox jumps over the lazy dog");

    const int T = 3;   // past the point where the reference step is visible, so the modes stand alone
    const std::vector<float> l_g = run_pass(cg.ctx, glob.model, tok, T);
    const std::vector<float> l_s = run_pass(cs.ctx, strm.model, tok, T);
    const std::vector<float> l_n = run_pass(cn.ctx, nomt.model, tok, T);
    CHECK(all_finite(l_g) && all_finite(l_s) && all_finite(l_n), "C3: a mode arm is not finite");
    CHECK(!bits_equal(l_g, l_s) && n_diff(l_g, l_s) > 1,
          "C3: global and per_stream give the same logits (%zu) - the mode does not pick the extent",
          n_diff(l_g, l_s));
    CHECK(!bits_equal(l_g, l_n) && n_diff(l_g, l_n) > 1,
          "C3: rms_match on and off give the same logits (%zu) - the flag does not reach the renormalisation",
          n_diff(l_g, l_n));
    CHECK(!bits_equal(l_s, l_n), "C3: per_stream and no-match give the same logits (%zu)", n_diff(l_s, l_n));

    CHECK(bits_equal(l_g, run_pass(ck.ctx, nokeys.model, tok, T)),
          "C3: with both mode keys absent the graph is not the global/match-on graph - the defaults the "
          "loader documents do not select the arithmetic");

    // an absent loop.cd_ref is the loader's own question (0407 reads it as "first"); this records which
    // arm a file without the key runs as, and refuses only the case where it runs as neither
    const std::vector<float> l_r = run_pass(cr.ctx, noref.model, tok, T);
    const bool as_first = bits_equal(l_r, l_g);
    const bool as_prev  = bits_equal(l_r, run_pass(cp.ctx, prev.model, tok, T));
    CHECK(as_first || as_prev,
          "C3: an absent loop.cd_ref runs as neither reference step - the default is not a step at all");
    printf("C3: note - an absent loop.cd_ref runs as '%s' at T=%d\n", as_first ? "first" : "prev", T);
}

// C3b: the block itself, on a synthetic stream, against the formula. The logits of a whole model are a
// poor instrument for arithmetic - a wrong extent and a wrong eps can agree by the time they reach the
// last block - so this compares the builder's output tensor element by element, on data that carries a
// massive channel of the kind the outlier rail exists for (loop_guards.py:47-50).
static void test_c3_cd_formula() {
    printf("C3: loop_cd_hidden is apply_loop_cd_hidden, element for element\n");

    const int64_t D = 32, S = 4, N = 3;        // [d, s, n] like the engine's hc stream; H = 128
    const int64_t H = D*S, nel = H*N;
    const double  omega = 0.15;

    auto make = [](unsigned seed, int64_t n, double outlier_at, double outlier) {
        std::vector<double> v(n);
        for (int64_t i = 0; i < n; i++) {
            seed = seed*1664525u + 1013904223u;
            v[i] = ((double) (seed >> 8))/8388608.0 - 1.0;      // [-1, 1)
        }
        if (outlier_at >= 0) {
            v[outlier_at] = outlier;
        }
        return v;
    };
    // one massive channel per token, in stream 0 of every token's block
    std::vector<double> mf(nel, 0.0), rf(nel, 0.0);
    {
        const std::vector<double> a = make(20261205u, nel, -1, 0.0), b = make(987654u, nel, -1, 0.0);
        for (int64_t k = 0; k < N; k++) {
            for (int64_t i = 0; i < H; i++) {
                mf[k*H + i] = a[k*H + i];
                rf[k*H + i] = b[k*H + i];
            }
            mf[k*H + 0] = 400.0;
        }
    }

    struct ggml_init_params ip = { /* .mem_size    = */ (size_t) (64*1024*1024),
                                   /* .mem_buffer  = */ NULL,
                                   /* .no_alloc    = */ false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        CHECK(false, "C3: ggml_init failed");
        return;
    }

    struct ggml_tensor * pa = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, S, N);
    struct ggml_tensor * pb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, S, N);
    for (int64_t i = 0; i < nel; i++) {
        ((float *) pa->data)[i] = (float) mf[i];
        ((float *) pb->data)[i] = (float) rf[i];
    }

    std::vector<float> got;
    auto run = [&](double om, int mode, bool match, double thresh, bool * returned) {
        struct ggml_tensor * o = loop_cd_hidden(ctx, pa, pb, (float) om, mode, match, (float) thresh);
        if (returned) {
            *returned = (o == pa);      // the inert case hands the stream back, node-free
            if (o == pa) {
                got.assign(mf.begin(), mf.end());
                return true;
            }
        }
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o);
        if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
            CHECK(false, "C3: the CD graph did not compute");
            got.clear();
            return false;
        }
        got.assign((float *) o->data, (float *) o->data + nel);
        return true;
    };
    auto cmp = [&](const std::vector<double> & want, const char * what) {
        double worst = 0.0;
        size_t bad   = 0;
        for (int64_t i = 0; i < nel; i++) {
            const double d = std::fabs((double) got[i] - want[i]);
            const double t = 1e-3*(1.0 + std::fabs(want[i]));
            if (d > worst) {
                worst = d;
            }
            if (d > t) {
                ++bad;
            }
        }
        CHECK(bad == 0, "C3: %s differs from the reference formula in %zu of %lld elements (worst %g)",
              what, bad, (long long) nel, worst);
    };

    int64_t flagged = 0;
    const int64_t n_flag_expected_global = [&]() {
        int64_t c = 0;
        for (int64_t k = 0; k < N; k++) {
            if (std::fabs(400.0) > 8.0*std::sqrt((400.0*400.0)/((double) H))) {
                c++;
            }
        }
        return c;
    }();
    CHECK(n_flag_expected_global == N, "C3: the fixture's massive channel is not an outlier at thresh 8 "
                                       "(%lld of %lld tokens) - the rail comparison would be vacuous",
          (long long) n_flag_expected_global, (long long) N);

    // global, match on: the reference's own call (rms_mode="global", rms_match_streams=True)
    std::vector<double> want = cd_expect(mf, rf, H, N, omega, true, 0.0, flagged);
    CHECK(run(omega, LLAMA_LOOP_CD_RMS_GLOBAL, true, 0.0, nullptr), "C3: the global arm did not run");
    cmp(want, "global rms match on");

    // per_stream: the same algebra over one stream, so the four streams keep four scales
    want = cd_expect(mf, rf, D, N*S, omega, true, 0.0, flagged);
    CHECK(run(omega, LLAMA_LOOP_CD_RMS_PER_STREAM, true, 0.0, nullptr), "C3: the per_stream arm did not run");
    cmp(want, "per_stream rms match on");
    const std::vector<float> g_stream = got;

    // match off: the extrapolation alone, no renormalisation
    want = cd_expect(mf, rf, H, N, omega, false, 0.0, flagged);
    CHECK(run(omega, LLAMA_LOOP_CD_RMS_GLOBAL, false, 0.0, nullptr), "C3: the no-match arm did not run");
    cmp(want, "global rms match off");
    const std::vector<float> g_nomatch = got;

    CHECK(!bits_equal(got, g_stream), "C3: match off and per_stream agree on the tensor");
    // the match is what it says: after global+match the rms of a token's block is the one it had before
    for (int64_t k = 0; k < N; k++) {
        double before = 0.0;
        want = cd_expect(mf, rf, H, N, omega, true, 0.0, flagged);   // recomputed for the label only
        (void) want;
        for (int64_t i = 0; i < H; i++) {
            before += mf[k*H + i]*mf[k*H + i];
        }
        const double rms_before = std::sqrt(before/(double) H);
        double after = 0.0;
        CHECK(run(omega, LLAMA_LOOP_CD_RMS_GLOBAL, true, 0.0, nullptr), "C3: the match arm did not re-run");
        for (int64_t i = 0; i < H; i++) {
            after += (double) got[k*H + i]*got[k*H + i];
        }
        const double rms_after = std::sqrt(after/(double) H);
        CHECK(std::fabs(rms_after - rms_before) <= 1e-3*rms_before,
              "C3: global rms match did not hold token %lld's rms: %g before, %g after",
              (long long) k, (double) rms_before, (double) rms_after);
        // and without the match it does not hold: the block's rms moves
        double nm = 0.0;
        for (int64_t i = 0; i < H; i++) {
            nm += (double) g_nomatch[k*H + i]*g_nomatch[k*H + i];
        }
        CHECK(std::fabs(std::sqrt(nm/(double) H) - rms_before) > 1e-6*rms_before,
              "C3: token %lld: rms_match off kept the rms anyway - the flag does nothing", (long long) k);
    }

    // the outlier rail: thresh 8 over the whole block flags the massive channel and keeps it exact
    CHECK(run(omega, LLAMA_LOOP_CD_RMS_GLOBAL, true, 8.0, nullptr), "C3: the guarded arm did not run");
    want = cd_expect(mf, rf, H, N, omega, true, 8.0, flagged);
    CHECK(flagged >= N, "C3: the guard flagged %lld channels - the comparison would be vacuous",
          (long long) flagged);
    cmp(want, "outlier rail, thresh 8");
    for (int64_t k = 0; k < N; k++) {
        CHECK(got[k*H + 0] == (float) 400.0,
              "C3: token %lld: the flagged channel left the reference value (%g)", (long long) k,
              (double) got[k*H + 0]);
    }
    CHECK(!bits_equal(got, g_stream),
          "C3: the guard agreed with nothing: excluding a channel from the rms sums did not change the rest");

    // per_stream carries its own rail: at thresh 8 a single 400.0 among 32 channels of stream 0 is only
    // ~5.7 rms, so it is no longer an outlier; thresh 2 makes it one again and the algebra must follow
    CHECK(run(omega, LLAMA_LOOP_CD_RMS_PER_STREAM, true, 2.0, nullptr), "C3: the per-stream guard did not run");
    want = cd_expect(mf, rf, D, N*S, omega, true, 2.0, flagged);
    CHECK(flagged >= N, "C3: the per-stream guard flagged %lld channels", (long long) flagged);
    cmp(want, "outlier rail, per_stream, thresh 2");

    // omega 0 hands the stream back before any node or cast (loop_math.py:519-520)
    bool returned = false;
    CHECK(run(0.0, LLAMA_LOOP_CD_RMS_PER_STREAM, true, 8.0, &returned), "C3: the omega 0 arm did not run");
    CHECK(returned, "C3: omega 0 built a graph instead of returning the stream it was given");

    ggml_free(ctx);
}

// C3c: the damper. riccati_damp_step bounds ||h_next - h_prev|| by rho*||prev_delta|| from pass 3 on,
// leaves a step already inside the bound alone, and contracts a nonzero step to h_prev when the
// previous delta is zero, "so zero-velocity stationary tokens cannot bypass contraction"
// (loop_guards.py:389-433). The reference does it in FP64; the tolerance here is the engine's FP32.
static void test_c3_riccati_damp() {
    printf("C3: loop_riccati_damp bounds the pass step the way riccati_damp_step does\n");

    const int64_t D = 16, S = 4, N = 2;    // the reference reduces over the whole stream of a token
    const int64_t H = D*S, nel = H*N;
    const float   rho = 0.58f;

    auto make = [](unsigned seed, int64_t n) {
        std::vector<double> v(n);
        for (int64_t i = 0; i < n; i++) {
            seed = seed*1664525u + 1013904223u;
            v[i] = ((double) (seed >> 8))/8388608.0 - 1.0;
        }
        return v;
    };
    const std::vector<double> vprev = make(11223344u, nel);
    const std::vector<double> vpd   = make(55667788u, nel);

    struct ggml_init_params ip = { /* .mem_size = */ (size_t) (32*1024*1024), NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        CHECK(false, "C3: ggml_init failed");
        return;
    }
    auto put = [&](const char * name, const std::vector<double> & v) {
        struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, S, N);
        for (int64_t i = 0; i < nel; i++) {
            ((float *) t->data)[i] = (float) v[i];
        }
        ggml_set_name(t, name);
        return t;
    };
    struct ggml_tensor * h_prev = put("h_prev", vprev);
    std::vector<double> vlong(nel), vshort(nel), vzero(nel, 0.0);
    for (int64_t i = 0; i < nel; i++) {
        vlong[i]  = vprev[i] + 8.0*vpd[i];      // a step far outside the bound
        vshort[i] = vprev[i] + 0.05*vpd[i];     // a step well inside it
    }
    struct ggml_tensor * h_long  = put("h_long", vlong);
    struct ggml_tensor * h_short = put("h_short", vshort);
    struct ggml_tensor * p_delta = put("prev_delta", vpd);

    auto run = [&](struct ggml_tensor * hp, struct ggml_tensor * hc, const struct ggml_tensor * pd,
                   float r, int pass_idx, bool * returned) {
        struct ggml_tensor * o = loop_riccati_damp(ctx, hp, hc, pd, r, pass_idx, 3);
        if (returned) {
            *returned = (o == hc);
            if (o == hc) {
                return std::vector<float>();
            }
        }
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o);
        if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
            CHECK(false, "C3: the damper graph did not compute");
            return std::vector<float>();
        }
        return std::vector<float>((float *) o->data, (float *) o->data + nel);
    };

    // the three early returns hand the candidate back without a node (loop_guards.py:402-409)
    bool ret = false;
    (void) run(h_prev, h_long, p_delta, 0.0f, 3, &ret);
    CHECK(ret, "C3: rho_guard 0 built a damper graph; 0 is off");
    (void) run(h_prev, h_long, p_delta, rho, 2, &ret);
    CHECK(ret, "C3: pass_idx 2 built a damper graph; the reference leaves passes below 3 untouched");
    (void) run(h_prev, h_long, nullptr, rho, 3, &ret);
    CHECK(ret, "C3: a pass without a previous delta built a damper graph");

    // the long step: out = h_prev + step*scale with scale = rho*||pd||/||step||, so the new step is
    // exactly at the bound and points where the old one pointed
    const std::vector<float> d = run(h_prev, h_long, p_delta, rho, 3, nullptr);
    CHECK(!d.empty(), "C3: the damper did not run");
    if (!d.empty()) {
        double worst = 0.0;
        size_t bad = 0;
        for (int64_t k = 0; k < N; k++) {
            double n_prev = 0.0, n_step = 0.0;
            for (int64_t i = 0; i < H; i++) {
                const double delta = vlong[k*H + i] - vprev[k*H + i];
                n_prev += vpd[k*H + i]*vpd[k*H + i];
                n_step += delta*delta;
            }
            n_prev = std::sqrt(n_prev);
            n_step = std::sqrt(n_step);
            CHECK(n_step > (double) rho*n_prev,
                  "C3: token %lld: the fixture's long step is inside the bound (%g <= %g) - the case tests "
                  "nothing", (long long) k, n_step, (double) rho*n_prev);
            double n_out = 0.0;
            for (int64_t i = 0; i < H; i++) {
                const double w = (double) d[k*H + i] - vprev[k*H + i];
                n_out += w*w;
            }
            n_out = std::sqrt(n_out);
            CHECK(n_out <= (double) rho*n_prev*(1.0 + 1e-3),
                  "C3: token %lld: after damping the step is %g, the bound is %g", (long long) k,
                  n_out, (double) rho*n_prev);
            // and the direction is the step's own: the damper contracts, it does not rotate
            for (int64_t i = 0; i < H; i++) {
                const double want = vprev[k*H + i] + (vlong[k*H + i] - vprev[k*H + i])
                                    *(rho*n_prev/n_step);
                const double dd = std::fabs((double) d[k*H + i] - want);
                if (dd > worst) {
                    worst = dd;
                }
                if (dd > 1e-3*(1.0 + std::fabs(want))) {
                    ++bad;
                }
            }
        }
        CHECK(bad == 0, "C3: the damped step differs from riccati_damp_step in %zu elements (worst %g)",
              bad, worst);
    }

    // the short step is left where the pass put it (scale 1; the reference still recomputes the sum, so
    // this is agreement to the arithmetic, not to the bit)
    const std::vector<float> s = run(h_prev, h_short, p_delta, rho, 3, nullptr);
    CHECK(!s.empty(), "C3: the short-step arm did not run");
    if (!s.empty()) {
        double worst = 0.0;
        for (int64_t i = 0; i < nel; i++) {
            worst = std::max(worst, std::fabs((double) s[i] - vshort[i]));
        }
        CHECK(worst <= 1e-5, "C3: an already-contracting step was changed by %g", worst);
    }

    // zero previous delta, nonzero step: the reference contracts to h_prev rather than let a stationary
    // token keep a step (loop_guards.py:426-431)
    struct ggml_tensor * p_zero = put("prev_zero", vzero);
    const std::vector<float> z = run(h_prev, h_long, p_zero, rho, 3, nullptr);
    CHECK(!z.empty(), "C3: the zero-delta arm did not run");
    if (!z.empty()) {
        double worst = 0.0;
        for (int64_t i = 0; i < nel; i++) {
            worst = std::max(worst, std::fabs((double) z[i] - vprev[i]));
        }
        CHECK(worst <= 1e-5, "C3: a zero previous delta left the step in place (worst %g)", worst);
    }

    ggml_free(ctx);
}

static void test_r14_adapter_sites_reach_the_forward() {
    printf("R14: every projection family the file carries reaches the forward\n");

    // Three files, one difference each: the plain adapter, the same file with the linear_attn
    // family's LoRA B zeroed, and the same file with the self_attn family's zeroed. A zeroed B is no
    // LoRA, so the family's delta is exactly zero while every other site keeps its values: a family
    // whose sites the graph finds answers differently from the plain file, a family whose sites the
    // graph asks for under a name the file never wrote is skipped and answers bit-identically. The
    // second family is the control - it is the one whose names the graph and the loader already
    // agree on, so it proves the probe can see an applied family at all.
    loaded plain(model_path("loop") + ".gguf", max_passes);
    loaded gdn(model_path("gdnloraoff") + ".gguf", max_passes);
    loaded sa(model_path("saloraoff") + ".gguf", max_passes);
    if (!plain || !gdn || !sa) {
        CHECK(false, "R14: loading failed (plain %d, linear_attn %d, self_attn %d)",
              (bool) plain, (bool) gdn, (bool) sa);
        return;
    }
    ctxed cp(plain.model), cg(gdn.model), cs(sa.model);
    if (!cp || !cg || !cs) {
        CHECK(false, "R14: context creation failed");
        return;
    }

    const std::vector<llama_token> tok = tokenize(plain.model, "the quick brown fox jumps over the lazy dog");

    for (int t = 1; t <= 3; t++) {
        ctxed * ctxs[] = { &cp, &cg, &cs };
        for (ctxed * c : ctxs) {
            CHECK(llama_set_loop_passes(c->ctx, t), "R14: T=%d is refused", t);
            llama_memory_seq_rm(llama_get_memory(c->ctx), 0, 0, -1);
        }
        const std::vector<float> lp = logits(cp.ctx, plain.model, tok);
        const std::vector<float> lg = logits(cg.ctx, gdn.model, tok);
        const std::vector<float> ls = logits(cs.ctx, sa.model, tok);
        CHECK(!lp.empty() && lp.size() == lg.size() && lp.size() == ls.size(), "R14: T=%d: the decodes do not agree"
              " on a logit count (%zu, %zu, %zu)", t, lp.size(), lg.size(), ls.size());
        if (lp.empty() || lp.size() != lg.size() || lp.size() != ls.size()) {
            continue;
        }
        const size_t n_gdn = n_diff(lp, lg);
        const size_t n_sa  = n_diff(lp, ls);
        if (t == 1) {
            // pass 0 carries no adapter at all (SPEC 1.1), so all three files must agree exactly
            CHECK(n_gdn == 0 && n_sa == 0, "R14: T=1 is pass 0 and runs no LoRA, yet the files differ"
                  " (%zu logits without the linear_attn family, %zu without the self_attn family)", n_gdn, n_sa);
            continue;
        }
        CHECK(n_sa > 0, "R14: T=%d: zeroing the self_attn LoRAs leaves the answer in %zu logits unchanged -"
              " the probe cannot see an applied family, so it cannot judge the other one", t, n_sa);
        // The sites under test: linear_attn.in_proj_qkv, .in_proj_z, .in_proj_b, .in_proj_a and
        // .out_proj sit in the file, in the looped core, and the graph asks for them. A graph that
        // asks under another name skips all five and answers bit-identically to the file whose five
        // adapters are zero - which is exactly what the name mismatch does.
        CHECK(n_gdn > 0, "R14: T=%d: zeroing the linear_attn LoRAs leaves the answer in %zu logits unchanged -"
              " the graph looks the five GDN sites up under names the loader never wrote, so it applies"
              " none of them", t, n_gdn);
    }
}

// R10: the trunk with NO coda. n_coda == 0 is the one shape where the graph crops the
// output-token rows at the end of the trunk instead of handing them to a coda, so it is the only
// shape in which two defects live. The pass loop updates s_prev and never the exit tensor, so with no
// coda the answer is the prelude's output at every pass count; and the crop is passed to every block
// of the last pass rather than to the last block, which leaves loop_cd_hidden and the riccati rails
// mixing a cropped tensor with their uncropped references. Both are invisible while a coda exists.
//
// Run as its own process (see the note above mtp_role), because the repeated crop is a shape change
// inside the graph and the engine's own check kills the process. Codes: 0 = as specified; 30/31 =
// load/context failed; 32 = T refused; 33 = decode failed; 34 = T=3 answered exactly like T=1; 35 = T=4
// answered exactly like T=3; 36 = non-finite.
static int nocoda_role(void) {
    const std::string path = getenv("QWEN4EXP_LOOP_NOCODA_PATH") ? getenv("QWEN4EXP_LOOP_NOCODA_PATH") : "";
    freopen("/tmp/qwen4exp-loop-nocoda-child.log", "w", stderr);
    llama_log_set(nullptr, nullptr);
    setenv("LLAMA_QWEN4EXP_LOOP_PASSES", "8", 1);
    loaded m(path, 8);
    if (!m) { return 30; }
    ctxed c(m.model);
    if (!c) { return 31; }
    const std::vector<llama_token> tok = { 8, 9, 10 };
    std::vector<std::vector<float> > out(5);
    for (int t = 1; t <= 4; t++) {
        if (!llama_set_loop_passes(c.ctx, t)) { return 32; }
        llama_memory_seq_rm(llama_get_memory(c.ctx), 0, 0, -1);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
        if (llama_decode(c.ctx, b) != 0) { return 33; }
        const float * l = llama_get_logits(c.ctx);
        if (!l) { return 33; }
        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
        out[t].assign(l, l + nv);
        if (!all_finite(out[t])) { return 36; }
    }
    if (bits_equal(out[1], out[3])) { return 34; }
    if (bits_equal(out[3], out[4])) { return 35; }
    return 0;
}

static void test_r10_no_coda() {
    printf("R10: a trunk with no coda\n");

    const int code = run_role("nocoda", {{"QWEN4EXP_LOOP_NOCODA_PATH", model_path("nocoda-live") + ".gguf"}});
    const char * why;
    switch (code) {
        case 0:   why = "ok"; break;
        case 34:  why = "T=3 answered exactly like T=1: with no coda the exit tensor keeps the prelude output"; break;
        case 35:  why = "T=4 answered exactly like T=3: the pass index does not reach the exit tensor"; break;
        case 33:  why = "the decode failed: the crop is applied to every block of the last pass, so the trunk feeds a cropped tensor back into itself"; break;
        case 36:  why = "the answer is not finite"; break;
        case 32:  why = "a pass count the file allows was refused"; break;
        case 31:  why = "context creation failed"; break;
        case 30:  why = "the n_coda == 0 file was refused by the loader"; break;
        case 106: why = "the child aborted (GGML_ABORT inside the graph); the tail of its log names it"; break;
        default:  why = code >= 100 ? "killed by a signal: the graph died on its own shapes" : "the child failed"; break;
    }
    CHECK(code == 0, "R10: the no-coda trunk at T=1..4: %s (code %d, child log /tmp/qwen4exp-loop-nocoda-child.log)%s", why,
          code, code == 106 ? tail_file("/tmp/qwen4exp-loop-nocoda-child.log", 4).c_str() : "");
}

// R12: the tail behind the coda runs (the shipped artifact's shape). The reference
// adapts [core_end, coda_end) with coda_end = min(n_layers, core_end + coda_lora_layers)
// (looped_qwen-next model.py:309-311) and then runs the WHOLE tail,
// `for lid in range(self.loop_cfg.core_end, n_layers)` (:804), unadapted beyond coda_end. The artifact
// is that shape: 48 blocks, core 16..32, coda_lora_layers 8, so blocks 40..47 run with no adapter.
// The fixture family carries it at its own scale: 4 blocks behind the core, 2 adapted, and
// blk.8.ffn_down.weight scaled by 1.25 in the second file of the pair. A graph that stops at
// core_end + coda_lora cannot see that scaling, so bit-identical answers name the defect exactly.
// Codes: 0 ok; 30/31 the tail file / its perturbed twin was refused by the loader; 32 context failed;
// 33 decode failed; 34 non-finite; 35 T=3 identical between the pair, the tail never ran; 36 T=1
// identical, so the probe does not reach the answer and the fixture is void; 37 T=3 identical to T=1,
// the passes did not change the answer; 38 the short-coda file was refused; 39 the coda-0 file was
// refused or its tail did not run.
static bool tail_pair(const std::string & plain, const std::string & pert, int & code) {
    const std::vector<llama_token> tok = { 8, 9, 10 };
    std::vector<std::vector<float> > a(4), b(4);

    {
        loaded m(plain, 8);
        if (!m) { code = 30; return false; }
        ctxed c(m.model);
        if (!c) { code = 32; return false; }
        for (int t = 1; t <= 3; t++) {
            if (!llama_set_loop_passes(c.ctx, t)) { code = 32; return false; }
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, 0, -1);
            llama_batch bt = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
            if (llama_decode(c.ctx, bt) != 0) { code = 33; return false; }
            const float * l = llama_get_logits(c.ctx);
            if (!l) { code = 33; return false; }
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
            a[t].assign(l, l + nv);
            if (!all_finite(a[t])) { code = 34; return false; }
        }
    }
    {
        loaded m(pert, 8);
        if (!m) { code = 31; return false; }
        ctxed c(m.model);
        if (!c) { code = 32; return false; }
        for (int t = 1; t <= 3; t++) {
            if (!llama_set_loop_passes(c.ctx, t)) { code = 32; return false; }
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, 0, -1);
            llama_batch bt = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
            if (llama_decode(c.ctx, bt) != 0) { code = 33; return false; }
            const float * l = llama_get_logits(c.ctx);
            if (!l) { code = 33; return false; }
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
            b[t].assign(l, l + nv);
            if (!all_finite(b[t])) { code = 34; return false; }
        }
    }

    // the control first: at T=1 the stock trunk runs all n_phys blocks, so the probe must move the
    // answer there. If it does not, the file pair says nothing about the loop.
    if (bits_equal(a[1], b[1])) { code = 36; return true; }
    if (bits_equal(a[3], b[3])) { code = 35; return true; }
    if (bits_equal(a[3], a[1])) { code = 37; return true; }
    code = 0;
    return true;
}

static int tail_role(void) {
    freopen("/tmp/qwen4exp-loop-tail-child.log", "w", stderr);
    llama_log_set(nullptr, nullptr);
    setenv("LLAMA_QWEN4EXP_LOOP_PASSES", "8", 1);
    int code = 0;

    if (!tail_pair(getenv("QWEN4EXP_LOOP_TAIL_PATH") ? getenv("QWEN4EXP_LOOP_TAIL_PATH") : "",
                   getenv("QWEN4EXP_LOOP_TAILPERT_PATH") ? getenv("QWEN4EXP_LOOP_TAILPERT_PATH") : "", code)) {
        return code;
    }
    if (code != 0) { return code; }

    // the same walk with nothing adapted behind the core: coda_lora_layers 0, two unadapted blocks
    if (!tail_pair(getenv("QWEN4EXP_LOOP_CODAFREE_PATH") ? getenv("QWEN4EXP_LOOP_CODAFREE_PATH") : "",
                   getenv("QWEN4EXP_LOOP_CODAFREEPERT_PATH") ? getenv("QWEN4EXP_LOOP_CODAFREEPERT_PATH") : "", code)) {
        return code == 30 || code == 31 ? 39 : code;
    }
    if (code != 0) { return code == 35 || code == 31 ? 39 : code; }

    // and the file the artifact's own key value makes: coda_lora_layers one below the range, which
    // has to LOAD (it is the shipped shape) and answer like the file whose tail it is
    {
        loaded m(getenv("QWEN4EXP_LOOP_SHORTCODA_PATH") ? getenv("QWEN4EXP_LOOP_SHORTCODA_PATH") : "", 8);
        if (!m) { return 38; }
        ctxed c(m.model);
        if (!c) { return 32; }
        const std::vector<llama_token> tok = { 8, 9, 10 };
        if (!llama_set_loop_passes(c.ctx, 3)) { return 32; }
        llama_memory_seq_rm(llama_get_memory(c.ctx), 0, 0, -1);
        llama_batch bt = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
        if (llama_decode(c.ctx, bt) != 0) { return 33; }
        const float * l = llama_get_logits(c.ctx);
        if (!l) { return 33; }
        const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
        const std::vector<float> sc(l, l + nv);
        if (!all_finite(sc)) { return 34; }
    }
    return 0;
}

static void test_r12_tail_runs() {
    printf("R12: the tail behind the coda runs\n");

    const std::vector<std::pair<std::string, std::string> > env = {
        { "QWEN4EXP_LOOP_TAIL_PATH",       model_path("tail") + ".gguf" },
        { "QWEN4EXP_LOOP_TAILPERT_PATH",   model_path("tailpert") + ".gguf" },
        { "QWEN4EXP_LOOP_CODAFREE_PATH",   model_path("codafree") + ".gguf" },
        { "QWEN4EXP_LOOP_CODAFREEPERT_PATH", model_path("codafreepert") + ".gguf" },
        { "QWEN4EXP_LOOP_SHORTCODA_PATH",  model_path("shortcoda") + ".gguf" },
    };
    const int code = run_role("tail", env);
    const char * why;
    switch (code) {
        case 0:   why = "ok"; break;
        case 30:  why = "the file with an adapted coda and an unadapted tail behind it was refused by "
                       "the loader - that is the shipped artifact's own shape (16 blocks behind the "
                       "core, coda_lora_layers 8)"; break;
        case 31:  why = "the tail-perturbed twin of that file was refused"; break;
        case 35:  why = "T=3 answered bit-identically with and without a tail weight moved: the graph "
                       "stops at core_end + coda_lora_layers and drops the unadapted tail"; break;
        case 36:  why = "T=1 also answered bit-identically, so the probe does not reach the answer at "
                       "all and the fixture pair is void"; break;
        case 37:  why = "T=3 answered exactly like T=1: the passes did not change the answer"; break;
        case 38:  why = "the artifact's own coda_lora_layers, fewer adapted blocks than the range "
                       "behind the core, was refused when the file is only asked to load"; break;
        case 39:  why = "the coda-0 file with a tail was refused, or its unadapted tail did not run"; break;
        case 33:  why = "the decode failed"; break;
        case 34:  why = "the answer is not finite"; break;
        case 32:  why = "the context or a pass count was refused"; break;
        case 106: why = "the child aborted (GGML_ABORT inside the graph); the tail of its log names it"; break;
        default:  why = code >= 100 ? "killed by a signal: the graph died on its own shapes" : "the child failed"; break;
    }
    CHECK(code == 0, "R12: the tail behind the coda at T=1..3: %s (code %d, child log /tmp/qwen4exp-loop-tail-child.log)%s",
          why, code, code >= 100 ? tail_file("/tmp/qwen4exp-loop-tail-child.log", 4).c_str() : "");
}

// R11: the state one pass writes belongs to that pass and to no other. The pass loop
// runs the core over the whole batch once per pass, and every pass reads and writes the memory rows of
// its own slot; the scheduler splits a batch longer than n_ubatch into several ubatches, so a pass that
// wrote into the next pass's rows, or a split that let pass 2 see pass 1's writes, shows up as the
// answer to a 12-token prefill not being the answer to the same 12 tokens fed one at a time. The
// comparison is arithmetic, not bitwise, and the bound is the one this tree's own recurrent-state cases
// use for the same question - tests/llama-context/cases-rs.cpp feeds a replay batch wider than
// n_ubatch and requires nmse <= 1e-4 against a context that chunked the same tokens differently
// ("random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4", :98). nmse there is
// sum((a-b)^2)/sum(a^2) over the compared logits (tests/llama-context/test-util.cpp:26-59), recomputed
// here because this binary does not link that harness.
static void test_r11_state_separation() {
    printf("R11: one pass's state is not another pass's, across a split batch\n");

    loaded full(model_path("fulladapter") + ".gguf", max_passes);
    if (!full) {
        CHECK(false, "R11: loading the model failed");
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(full.model));
    // synthetic ids, so the batch length is the test's own: the fixture's vocab is small and a text of
    // the right length is not guaranteed by the tokenizer
    std::vector<llama_token> tok;
    for (int i = 0; i < 12 && 10 + i < n_vocab; i++) {
        tok.push_back((llama_token) (10 + i));
    }
    CHECK((int) tok.size() == 12, "R11: the fixture's vocab is too small for a split batch (%d tokens)",
          (int) tok.size());

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 24;   // the whole batch goes in one decode
    cp.n_ubatch        = 4;    // and the scheduler cuts it into 3 ubatches
    cp.n_seq_max       = 1;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;

    const auto answer = [&](llama_context * c) {
        const float * l = llama_get_logits(c);
        return l ? std::vector<float>(l, l + n_vocab) : std::vector<float>{};
    };

    for (int t = 2; t <= 4; t++) {
        llama_context * c1 = llama_init_from_model(full.model, cp);
        llama_context * c2 = llama_init_from_model(full.model, cp);
        llama_context * c3 = llama_init_from_model(full.model, cp);
        if (!c1 || !c2 || !c3 || !llama_set_loop_passes(c1, t) || !llama_set_loop_passes(c2, t)
            || !llama_set_loop_passes(c3, t)) {
            CHECK(false, "R11: T=%d: a context with a split batch failed", t);
            if (c1) { llama_free(c1); }
            if (c2) { llama_free(c2); }
            if (c3) { llama_free(c3); }
            return;
        }
        // one prefill of the whole batch
        std::vector<float> whole;
        {
            llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
            if (llama_decode(c1, b) == 0) {
                whole = answer(c1);
            }
        }
        // the same batch, token by token, on its own context
        std::vector<float> incr;
        bool ok = true;
        for (size_t i = 0; ok && i < tok.size(); i++) {
            llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data() + i), 1);
            ok = llama_decode(c2, b) == 0;
            if (ok) {
                incr = answer(c2);
            }
        }
        llama_free(c1);
        llama_free(c2);

        CHECK(!whole.empty() && !incr.empty(), "R11: T=%d: %s did not answer", t,
              whole.empty() ? "the whole-batch prefill" : "the incremental decode");
        if (whole.empty() || incr.empty()) {
            return;
        }
        // the literal shape of the item: a prefill of part of the batch, the rest decoded one token at
        // a time, on a third context. This is the arm that moves when a pass's state is written at the
        // wrong token offset, because the chunk boundary then falls inside the rows a pass owns.
        std::vector<float> hyb;
        {
            bool okh = llama_decode(c3, llama_batch_get_one(const_cast<llama_token *>(tok.data()), 8))
                       == 0;
            for (size_t i = 8; okh && i < tok.size(); i++) {
                okh = llama_decode(c3, llama_batch_get_one(const_cast<llama_token *>(tok.data() + i),
                                                           1)) == 0;
                if (okh) {
                    hyb = answer(c3);
                }
            }
        }
        llama_free(c3);
        CHECK(!hyb.empty(), "R11: T=%d: the chunk-then-incremental arm did not answer", t);
        if (hyb.empty()) {
            return;
        }
        float worst_h = 0.0f;
        double num_h = 0.0, den_h = 0.0;
        for (size_t i = 0; i < whole.size(); i++) {
            worst_h = std::max(worst_h, std::fabs(whole[i] - hyb[i]));
            const double d = (double) whole[i] - (double) hyb[i];
            num_h += d*d; den_h += (double) hyb[i] * (double) hyb[i];
        }
        const double nmse_h = den_h > 0.0 ? num_h/den_h : (num_h > 0.0 ? 1e300 : 0.0);
        const int ah = (int) std::distance(whole.begin(), std::max_element(whole.begin(), whole.end()));
        const int bh = (int) std::distance(hyb.begin(), std::max_element(hyb.begin(), hyb.end()));
        printf("R11: note - T=%d: whole-batch vs 8-token-prefill-then-decode differ by at most %g "
               "(nmse %g), argmax %d vs %d\n", t, worst_h, nmse_h, ah, bh);
        CHECK(ah == bh, "R11: T=%d: a prefill split at 8 tokens disagrees with the whole prefill on the "
              "next token", t);
        CHECK(worst_h <= 0.01f && nmse_h <= 1e-4,
              "R11: T=%d: prefill-all differs from prefill + incremental decode by %g (nmse %g) - a pass "
              "writes state at the token offset of its ubatch instead of the sequence's", t, worst_h,
              nmse_h);
        float worst = 0.0f;
        float scale = 0.0f;
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < whole.size(); i++) {
            worst = std::max(worst, std::fabs(whole[i] - incr[i]));
            scale = std::max(scale, std::fabs(whole[i]));
            const double d = (double) whole[i] - (double) incr[i];
            num += d*d; den += (double) incr[i] * (double) incr[i];
        }
        const double nmse = den > 0.0 ? num/den : (num > 0.0 ? 1e300 : 0.0);
        const int a = (int) std::distance(whole.begin(), std::max_element(whole.begin(), whole.end()));
        const int b = (int) std::distance(incr.begin(), std::max_element(incr.begin(), incr.end()));
        printf("R11: note - T=%d: whole-batch vs token-by-token differs by at most %g (nmse %g) on "
               "logits of at most %g, argmax %d vs %d\n", t, worst, nmse, scale, a, b);
        CHECK(a == b, "R11: T=%d: the two ways of feeding the same batch disagree on the next token",
              t);
        // the threshold is placed between two measurements, not guessed: the clean graph moves by at
        // most 2.8e-4 over T=2..4 on logits of ~1.5, and mutation M1 (every pass reads slot 0's rows,
        // the defect this item is about) moves the same comparison by 0.26 at T=3 and 0.38 at T=4.
        // 0.01 sits between them with a factor 36 above the clean arm and 26 below the broken one.
        CHECK(worst <= 0.01f && nmse <= 1e-4,
              "R11: T=%d: the same batch answered whole differs from the same batch answered token by "
              "token by %g (nmse %g) - a pass reads state that another pass wrote, or the ubatch split "
              "crosses the slot rows", t, worst, nmse);
    }

    // and the pass counts still differ from each other with a split batch, which is what says the
    // comparison above ran a looped forward and not a fall-through to the stock graph
    std::vector<std::vector<float>> by_t;
    for (int t = 2; t <= 4; t++) {
        llama_context * c = llama_init_from_model(full.model, cp);
        if (!c || !llama_set_loop_passes(c, t)) {
            CHECK(false, "R11: T=%d context failed", t);
            if (c) { llama_free(c); }
            return;
        }
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data()), (int) tok.size());
        const int rc = llama_decode(c, b);
        by_t.push_back(rc == 0 ? answer(c) : std::vector<float>{});
        llama_free(c);
        CHECK(all_finite(by_t.back()), "R11: T=%d with a split batch is not finite", t);
    }
    CHECK(!bits_equal(by_t[1], by_t[0]),
          "R11: with a split batch T=3 answers exactly like T=2 - the pass loop is not running over the "
          "whole batch");
    CHECK(!bits_equal(by_t[2], by_t[1]),
          "R11: with a split batch T=4 answers exactly like T=3 - the pass loop is not running over the "
          "whole batch");
}

int main(void) {
    // the roles a child process runs, before anything of the engine is initialised here: a child must
    // reach the engine as the only thread of a fresh process (see run_role)
    if (const char * role = getenv("QWEN4EXP_LOOP_CHILD")) {
        const std::string r(role);
        if (r == "mtp") {
            return mtp_role();
        }
        if (r == "nocoda") {
            return nocoda_role();
        }
        if (r == "tail") {
            return tail_role();
        }
        fprintf(stderr, "unknown child role\n");
        return 99;
    }

    ggml_time_init();
    llama_log_set(test_log, nullptr);

    if (!make_fixtures()) {
        return 0;
    }

    test_r1_stock_identity();
    test_r2_no_mtp();
    test_r3_zero_adapter();
    test_r4_slots();
    test_r5_adapter_is_live();
    test_r6_loader();
    test_r7_positions();
    test_r8_mtp_head();
    test_r9_fused_orientation();
    test_r10_no_coda();
    test_r11_state_separation();
    test_r12_tail_runs();
    test_r14_adapter_sites_reach_the_forward();

    test_c1_cd_inertness();
    test_c2_guard_rails();
    test_c3_rms_modes();
    test_c3_cd_formula();
    test_c3_riccati_damp();

    if (n_failed > 0) {
        printf("FAILED: %d checks\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
