// Tests for the looped 27B port (qwen35_loop): the v3 loader contract, the per-pass cache slots and
// the runtime pass API, on the dense qwen35 base. CPU only, synthetic fixture, no download.
//
// Fixture: tools/qwen35-loop-fixture.py writes a dense qwen35 model and the qwen35_loop variant of the
// SAME bytes, plus a "wide" qwen35 file whose trunk is the loop file's slot space. Schema:
// SPEC-looped-27b.md §8.1. The tiny geometry the fixture uses, because several assertions below quote
// it: n_embd 64, n_ff 128, 4 heads of 8 with 2 kv heads, gated-delta-net blocks with key_dim 32 /
// value_dim 48 / conv_dim 112, full_attention_interval 4, n_base 4 + core [4,8) + n_coda 4 = 12
// physical blocks, one MTP block, loop.count 4, loop.max_passes 8, loop.gate_slots 7, ranks
// entry 128 / mixer 128 / lora 16, so the slot space is 12 + (8-1)*4 = 40 rows with MTP at 40.
//
// R1  T=1 is stock qwen35, to the bit. Only the identity half lives here: what this patch ships is
//     the arch, the loader and the slots, and it deliberately builds no looped graph, so every decode
//     it can run is a T=1 decode. The pass-to-pass arithmetic is the graph package's test.
// R2  a qwen35_loop file loads on this pin's loader and its keys land where the caller can read them;
//     loop.count == 1 skips the adapter; a file with no MTP block loads and is stock too.
// R3  the slot space: n_layer == n_phys + (reserved-1)*n_core, the slot -> physical layer map, shared
//     weight bytes, the state geometry of the slots, and the reserve with and without the env.
// R4  the runtime pass API on a model with no looped graph: what it accepts, what it refuses and with
//     which reason, and that a refusal changes nothing.
// R6  the loader's key and shape contract, and its refusals - the foreign Flash-Next keys and tensors
//     among them.
// R8  the slot rows keep the kind of the block they alias (gated-delta-net or dense attention), which
//     is what makes the reserved recurrent state equal the same-shaped plain qwen35 model's.
//
// Not here, because they need the looped graph (the sibling package): R5 a live adapter moves the
// forward at T>=2 and not at T=1; the R1 half that says a zero adapter equals the unlooped model at
// every pass count; R7 positions follow tokens, not passes.

#include "llama.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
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
    static const std::string dir = (std::filesystem::temp_directory_path() / "qwen35-loop-fixture").string();
    std::filesystem::create_directories(dir);
    return dir + "/qwen35-loop-" + name;
}

// the fixture pair (and the mutated variants the refusal tests need)
static bool make_fixtures() {
    const std::string py = QWEN35_LOOP_FIXTURE;
    struct Var { const char * tag; const char * mutate; const char * extra; };
    const Var vars[] = {
        { "loop",        "none",           "--wide"  },
        { "count1",      "count1",         ""        },
        { "nomtp",       "none",           "--no-mtp" },
        { "countmax",    "count-eq-max",   ""        },
        { "zero",        "zero-adapter",   ""        },
        { "v31",         "none",           "--t-max 4" },
        { "novary",      "none",           "--varying absent" },
        { "cdkeys",      "cd-keys",        ""        },
        { "nokeys",      "skip-loop-keys", ""        },
        { "notensor",    "skip-loop-tensors", ""     },
        { "nolimit",     "no-loop-count",  ""        },
        { "badcount",    "bad-count",      ""        },
        { "badstart",    "bad-start",      ""        },
        { "badend",      "bad-end",        ""        },
        { "badcoda",     "bad-coda",       ""        },
        { "badslots",    "bad-slots",      ""        },
        { "gaterank",    "only-gate-rank", ""        },
        { "noranks",     "no-rank-keys",   ""        },
        { "bada",        "bad-rank-a",     ""        },
        { "badb",        "bad-rank-b",     ""        },
        { "badentry",    "bad-rank-entry", ""        },
        { "badmixer",    "bad-rank-mixer", ""        },
        { "badwidth",    "bad-gate-width", ""        },
        { "dflash",      "dflash",         ""        },
        { "hyper",       "hyper-tensor",   ""        },
        { "rstd",        "alpha-rstd",     ""        },
        { "phi",         "mixer-phi",      ""        },
        { "hyperkey",    "hyper-key",      ""        },
        { "varyyes",     "varying-true",   ""        },
        { "badtmax",     "none",           "--t-max 9" },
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

// the slot space is reserved at load; LLAMA_QWEN35_LOOP_PASSES is how a test asks for another reserve
// than the artifact's maximum. env_passes == nullptr leaves the variable unset.
struct loaded {
    llama_model * model = nullptr;

    loaded(const std::string & path, const char * env_passes = nullptr) {
        if (env_passes) {
            setenv("LLAMA_QWEN35_LOOP_PASSES", env_passes, 1);
        } else {
            unsetenv("LLAMA_QWEN35_LOOP_PASSES");
        }
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        g_log.clear();
        model = llama_model_load_from_file(path.c_str(), mp);
    }

    ~loaded() { if (model) { llama_model_free(model); } unsetenv("LLAMA_QWEN35_LOOP_PASSES"); }
    operator bool() const { return model != nullptr; }
};

struct ctxed {
    llama_context * ctx = nullptr;

    ctxed(llama_model * model, uint32_t n_ctx = 256) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = n_ctx;
        cp.n_batch   = 64;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        ctx = llama_init_from_model(model, cp);
    }

    ~ctxed() { if (ctx) { llama_free(ctx); } }
    operator bool() const { return ctx != nullptr; }
};

static std::vector<float> logits(llama_context * ctx, llama_model * model,
                                 const std::vector<llama_token> & tokens) {
    if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(tokens.data()),
                                              (int32_t) tokens.size())) != 0) {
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
    } else {
        out.resize(n);
    }
    return out;
}

// exact comparison, not a tolerance: the T=1 path is the stock graph, so the two runs differ only by
// what this patch changed. A tolerance would hide a reordered accumulation.
static bool same_logits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

static const char * prompts[] = {
    "hello world",
    "the quick brown fox jumps over the lazy dog",
    "a loop is a block run more than once; 0123456789",
};

// R1 + R2: the loop file at its default pass count is the stock model, to the bit
static void test_stock_identity(void) {
    printf("qwen35-loop stock identity (R1, R2)\n");

    struct Pair { const char * tag; const char * what; };
    const Pair pairs[] = {
        { "loop",   "qwen35_loop with the adapter loaded" },
        { "count1", "qwen35_loop with loop.count 1 (adapter skipped)" },
        { "zero",   "qwen35_loop with an arithmetically zero adapter" },
        { "v31",    "qwen35_loop carrying loop.t_max" },
        { "novary", "qwen35_loop without loop.varying" },
        { "cdkeys", "qwen35_loop carrying the LoopCD keys this patch ignores" },
    };

    for (const auto & p : pairs) {
        loaded base(model_path(p.tag) + ".base.gguf");
        loaded loop(model_path(p.tag) + ".gguf");
        CHECK(base.model != nullptr, "%s: the dense qwen35 reference did not load", p.tag);
        CHECK(loop.model != nullptr, "%s: the qwen35_loop file did not load (%s)", p.what,
              g_log.c_str());
        if (!base.model || !loop.model) {
            continue;
        }
        ctxed cb(base.model), cl(loop.model);
        CHECK(cb.ctx && cl.ctx, "%s: a context did not initialize", p.tag);
        if (!cb.ctx || !cl.ctx) {
            continue;
        }
        // the fresh context runs at one pass: the file's loop.count is what the caller is told, not
        // what is silently run
        CHECK(llama_get_loop_passes(cl.ctx) == 1, "%s: a fresh looped context runs at %u passes, "
              "not 1", p.tag, llama_get_loop_passes(cl.ctx));
        for (const char * text : prompts) {
            const std::vector<llama_token> t = tokenize(base.model, text);
            CHECK(!t.empty(), "%s: the fixture vocab tokenized nothing", p.tag);
            const std::vector<float> a = logits(cb.ctx, base.model, t);
            const std::vector<float> b = logits(cl.ctx, loop.model, t);
            CHECK(!a.empty() && a.size() == b.size() && same_logits(a, b),
                  "%s: T=1 logits differ from stock qwen35 for \"%s\" (%zu vs %zu values)",
                  p.what, text, a.size(), b.size());
        }
    }

    // R2, the other half: the shipped shape, blocks and no MTP head in the file
    loaded base(model_path("nomtp") + ".base.gguf");
    loaded loop(model_path("nomtp") + ".gguf");
    CHECK(base.model && loop.model, "the no-MTP pair did not load (%s)", g_log.c_str());
    if (base.model && loop.model) {
        CHECK(llama_model_n_layer_nextn(loop.model) == 0, "a --no-mtp file reports n_layer_nextn %d",
              llama_model_n_layer_nextn(loop.model));
        ctxed cb(base.model), cl(loop.model);
        for (const char * text : prompts) {
            const std::vector<llama_token> t = tokenize(base.model, text);
            CHECK(same_logits(logits(cb.ctx, base.model, t), logits(cl.ctx, loop.model, t)),
                  "no-MTP: T=1 logits differ for \"%s\"", text);
        }
    }
}

// R3 + R8: the slot space, the map, the bytes, the state geometry, and the reserve
static void test_slots(void) {
    printf("qwen35-loop cache slots (R3, R8)\n");

    const uint32_t n_phys = 12, n_core = 4, core0 = 4, max_passes = 8, count = 4;
    const uint32_t n_slot = n_phys + (max_passes - 1) * n_core;      // 40

    loaded loop(model_path("loop") + ".gguf");
    CHECK(loop.model != nullptr, "the loop file did not load (%s)", g_log.c_str());
    if (!loop.model) {
        return;
    }
    CHECK(llama_model_loop_passes_max(loop.model) == max_passes, "loop_passes_max %u, expected %u",
          llama_model_loop_passes_max(loop.model), max_passes);
    CHECK(llama_model_loop_passes_reserved(loop.model) == max_passes, "the slots are reserved for %u "
          "passes, expected the artifact's maximum %u", llama_model_loop_passes_reserved(loop.model),
          max_passes);
    CHECK(llama_model_loop_passes_default(loop.model) == count, "loop_passes_default %u, expected the "
          "file's loop.count %u", llama_model_loop_passes_default(loop.model), count);
    CHECK(llama_model_n_layer(loop.model) == (int32_t) n_slot, "the trunk is %d rows, expected the slot "
          "space %u", llama_model_n_layer(loop.model), n_slot);
    CHECK(llama_model_n_layer_nextn(loop.model) == 1, "n_layer_nextn %d, expected 1",
          llama_model_n_layer_nextn(loop.model));

    // the map: physical rows are themselves, slots fold onto the core, the MTP row moves behind them
    for (uint32_t i = 0; i < n_phys; ++i) {
        CHECK(llama_model_loop_layer_phys(loop.model, (int32_t) i) == (int32_t) i,
              "layer %u maps to %d, expected itself", i, llama_model_loop_layer_phys(loop.model, (int32_t) i));
    }
    for (uint32_t i = n_phys; i < n_slot; ++i) {
        const int32_t want = (int32_t) (core0 + (i - n_phys) % n_core);
        CHECK(llama_model_loop_layer_phys(loop.model, (int32_t) i) == want,
              "slot %u maps to %d, expected the core layer %d", i,
              llama_model_loop_layer_phys(loop.model, (int32_t) i), want);
        CHECK(llama_model_loop_shares_weights(loop.model, (int32_t) i),
              "slot %u does not share its layer's weight bytes", i);
    }
    // layer_phys is the adopted 0137 map: a graph row -> the row of the FILE it takes its weights
    // from. The MTP block sits behind the trunk in the file, so its row maps to n_phys - and it is
    // not folded onto the core, which is what shares_weights below checks.
    CHECK(llama_model_loop_layer_phys(loop.model, (int32_t) n_slot) == (int32_t) n_phys,
          "the MTP row %u maps to %d, expected the file's MTP block %u", n_slot,
          llama_model_loop_layer_phys(loop.model, (int32_t) n_slot), n_phys);
    CHECK(!llama_model_loop_shares_weights(loop.model, (int32_t) n_slot),
          "the MTP row shares its weight bytes with a core block");
    for (uint32_t i = 0; i < n_phys; ++i) {
        CHECK(!llama_model_loop_shares_weights(loop.model, (int32_t) i),
              "physical layer %u reports shared weight bytes", i);
    }

    // R8 without the graph: the reserved state is the state of a plain qwen35 model with the same
    // number of rows, which is only true if every slot kept the kind of the block it aliases
    loaded wide(model_path("loop") + ".wide.gguf");
    CHECK(wide.model != nullptr, "the wide qwen35 reference did not load (%s)", g_log.c_str());
    if (wide.model) {
        CHECK(llama_model_n_layer(wide.model) == (int32_t) n_slot, "the wide reference has %d rows",
              llama_model_n_layer(wide.model));
        ctxed cl(loop.model), cw(wide.model);
        CHECK(cl.ctx && cw.ctx, "a context for the state comparison did not initialize");
        if (cl.ctx && cw.ctx) {
            const size_t sl = llama_state_get_size(cl.ctx), sw = llama_state_get_size(cw.ctx);
            // The state header starts with the architecture name as a length-prefixed string, and
            // that is the only field these two dumps differ in (checked byte by byte on the first 96
            // bytes of both blobs, 05.12.2026: after the name the per-layer records line up exactly).
            // So the comparison is fair once the name is taken out; what it proves is the geometry -
            // every slot row carries the state of the block it aliases.
            const size_t dl = strlen("qwen35_loop");   // general.architecture of the two files
            const size_t dw = strlen("qwen35");
            CHECK(sl - dl == sw - dw, "the looped model reserves %zu bytes of state (%zu of name), the "
                  "same-shaped dense model %zu (%zu): the slot rows did not inherit their layer's "
                  "kind", sl, dl, sw, dw);
        }
    }

    // the reserve, asked smaller: the slots and the map follow, the artifact's ceiling does not move
    for (uint32_t r = 1; r <= max_passes; ++r) {
        const std::string want = std::to_string(r);
        loaded l(model_path("loop") + ".gguf", want.c_str());
        CHECK(l.model != nullptr, "reserve %u: the file did not load (%s)", r, g_log.c_str());
        if (!l.model) {
            continue;
        }
        CHECK(llama_model_loop_passes_reserved(l.model) == r, "reserve %u: reserved is %u",
              r, llama_model_loop_passes_reserved(l.model));
        CHECK(llama_model_loop_passes_max(l.model) == max_passes, "reserve %u: the artifact ceiling "
              "moved to %u", r, llama_model_loop_passes_max(l.model));
        CHECK(llama_model_n_layer(l.model) == (int32_t) (n_phys + (r - 1) * n_core),
              "reserve %u: the trunk is %d rows", r, llama_model_n_layer(l.model));
        if (r > 1) {
            const uint32_t last = n_phys + (r - 1) * n_core - 1;
            CHECK(llama_model_loop_layer_phys(l.model, (int32_t) last) == (int32_t) (core0 + n_core - 1),
                  "reserve %u: its last slot %u maps to %d, expected %u", r, last,
                  llama_model_loop_layer_phys(l.model, (int32_t) last), core0 + n_core - 1);
            CHECK(llama_model_loop_layer_phys(l.model, (int32_t) (last + 1)) == (int32_t) n_phys,
                  "reserve %u: the MTP row %u maps to %d, expected the file's MTP block %u", r,
                  last + 1, llama_model_loop_layer_phys(l.model, (int32_t) (last + 1)), n_phys);
        }
    }

    // an env outside the artifact's range is a refusal, not a clamp
    for (const char * bad : { "0", "-1", "9", "abc" }) {
        loaded l(model_path("loop") + ".gguf", bad);
        CHECK(l.model == nullptr, "LLAMA_QWEN35_LOOP_PASSES=%s loaded anyway", bad);
        CHECK(refused("LLAMA_QWEN35_LOOP_PASSES"), "the refusal of %s did not name the variable (%s)",
              bad, g_log.c_str());
    }

    // the keys a caller reads: the ranks through the API, the new axes through the artifact
    auto meta = [](llama_model * m, const char * key) -> std::string {
        char buf[64] = {};
        const int32_t n = llama_model_meta_val_str(m, key, buf, sizeof(buf));
        return n > 0 ? std::string(buf, (size_t) n) : std::string();
    };
    CHECK(llama_model_loop_entry_rank(loop.model) == 128, "loop_entry_rank %u",
          llama_model_loop_entry_rank(loop.model));
    CHECK(llama_model_loop_mixer_rank(loop.model) == 128, "loop_mixer_rank %u",
          llama_model_loop_mixer_rank(loop.model));
    CHECK(llama_model_loop_lora_rank(loop.model) == 16, "loop_lora_rank %u",
          llama_model_loop_lora_rank(loop.model));
    CHECK(meta(loop.model, "qwen35_loop.loop.gate_slots") == "7", "loop.gate_slots reads \"%s\", "
          "expected the 7 rows of max_passes-1", meta(loop.model, "qwen35_loop.loop.gate_slots").c_str());
    CHECK(meta(loop.model, "qwen35_loop.loop.t_max").empty(), "v3 carries loop.t_max: \"%s\"",
          meta(loop.model, "qwen35_loop.loop.t_max").c_str());
    loaded v31(model_path("v31") + ".gguf");
    if (v31.model) {
        CHECK(meta(v31.model, "qwen35_loop.loop.t_max") == "4", "loop.t_max reads \"%s\", expected 4",
              meta(v31.model, "qwen35_loop.loop.t_max").c_str());
    }
    // loop.gate_rank is the retired Flash-Next key; it is not the 7 axis and must not be read as one
    loaded gaterank(model_path("gaterank") + ".gguf");
    CHECK(gaterank.model == nullptr, "a file with only loop.gate_rank loaded (%s)", g_log.c_str());
}

// R4: the runtime pass API on a model whose looped graph does not exist yet
static void test_pass_api(void) {
    printf("qwen35-loop pass API (R4)\n");

    loaded loop(model_path("loop") + ".gguf");
    CHECK(loop.model != nullptr, "the loop file did not load (%s)", g_log.c_str());
    if (!loop.model) {
        return;
    }
    ctxed c(loop.model);
    CHECK(c.ctx != nullptr, "the context did not initialize");
    if (!c.ctx) {
        return;
    }
    CHECK(llama_get_loop_passes(c.ctx) == 1, "a fresh context runs at %u", llama_get_loop_passes(c.ctx));
    g_log.clear();
    CHECK(llama_set_loop_passes(c.ctx, 1), "setting one pass was refused (%s)", g_log.c_str());
    CHECK(llama_get_loop_passes(c.ctx) == 1, "after set(1) the context runs at %u",
          llama_get_loop_passes(c.ctx));

    // above the reserve: a refusal with the arithmetic in it, and nothing changes
    g_log.clear();
    CHECK(!llama_set_loop_passes(c.ctx, 9), "9 passes were accepted; the reserve is %u",
          llama_model_loop_passes_reserved(loop.model));
    CHECK(refused("outside the"), "the refusal of 9 passes gave no reason (%s)", g_log.c_str());
    CHECK(refused("8"), "the refusal of 9 passes did not name the reserve (%s)", g_log.c_str());
    CHECK(llama_get_loop_passes(c.ctx) == 1, "a refused set changed the count to %u",
          llama_get_loop_passes(c.ctx));
    g_log.clear();
    CHECK(!llama_set_loop_passes(c.ctx, 0), "0 passes were accepted");
    CHECK(refused("outside the"), "the refusal of 0 passes gave no reason");

    // inside the reserve: the looped graph exists, so every count up to the reserve is accepted and
    // the context runs at it. Package 0419 built the graph; before it these sets were refused with
    // the reason "cannot run yet".
    for (uint32_t t = 2; t <= llama_model_loop_passes_reserved(loop.model); t++) {
        g_log.clear();
        CHECK(llama_set_loop_passes(c.ctx, t), "%u passes were refused (%s)", t, g_log.c_str());
        CHECK(llama_get_loop_passes(c.ctx) == t, "after set(%u) the context runs at %u",
              t, llama_get_loop_passes(c.ctx));
    }

    // the count belongs to the context: a second one on the same model is unaffected by the first
    ctxed d(loop.model);
    CHECK(llama_get_loop_passes(d.ctx) == 1, "a second context inherits %u passes",
          llama_get_loop_passes(d.ctx));

    // a dense qwen35 model is not a looped model: no reserve, no count, and the count is reported as 0
    loaded base(model_path("loop") + ".base.gguf");
    CHECK(base.model != nullptr, "the dense reference did not load");
    if (base.model) {
        CHECK(llama_model_loop_passes_max(base.model) == 0, "a dense qwen35 model declares %u passes",
              llama_model_loop_passes_max(base.model));
        ctxed cb(base.model);
        CHECK(llama_get_loop_passes(cb.ctx) == 0, "a dense qwen35 context reports %u passes",
              llama_get_loop_passes(cb.ctx));
        g_log.clear();
        CHECK(!llama_set_loop_passes(cb.ctx, 1), "one pass was set on a model that is not looped");
    }
}

// R6: the key and shape contract, and the refusals
static void test_loader_contract(void) {
    printf("qwen35-loop loader contract (R6)\n");

    struct Case { const char * tag; const char * why; };
    const Case refusals[] = {
        // the loop schema is not optional
        { "nokeys",   "loop.start"          },
        { "nolimit",  "loop.count"          },
        { "badcount", "loop.count"          },
        { "badstart", "loop.start"          },
        { "badend",   "loop.end"            },
        { "badcoda",  "loop.coda_lora_layers" },
        { "badslots", "loop.gate_slots"     },
        { "noranks",  "loop.entry_rank"     },
        { "badtmax",  "loop.t_max"          },
        // shapes: a rank or a gate axis that does not agree with the keys is refused naming the tensor
        { "notensor", "loop_entry"          },
        { "bada",     "lora_qkv"            },
        { "badb",     "lora_up"             },
        { "badentry", "loop_entry_a"        },
        { "badmixer", "loop_mix"            },
        { "badwidth", "loop.gate_slots"     },
        // the Flash-Next schema, which is not this base's schema
        { "dflash",   "dflash_bridges"      },
        { "hyper",    "hyper"               },
        { "rstd",     "alpha_rstd"          },
        { "phi",      "mixer_phi"           },
        { "hyperkey", "loop.hc_count"       },
        { "varyyes",  "loop.varying"        },
    };
    for (const auto & r : refusals) {
        loaded l(model_path(r.tag) + ".gguf");
        CHECK(l.model == nullptr, "%s: the file loaded, expected a refusal naming %s", r.tag, r.why);
        CHECK(refused(r.why), "%s: the refusal did not name %s (%s)", r.tag, r.why, g_log.c_str());
    }

    // what must NOT be refused
    const Case accepted[] = {
        { "countmax", "loop.count == loop.max_passes is legal" },
        { "count1",   "loop.count 1 with the adapter in the file is legal" },
        { "v31",      "loop.t_max inside the range is legal" },
        { "cdkeys",   "the LoopCD keys belong to the FX-cd package and are left alone here" },
    };
    for (const auto & a : accepted) {
        g_log.clear();
        loaded l(model_path(a.tag) + ".gguf");
        CHECK(l.model != nullptr, "%s: %s, the file was refused (%s)", a.tag, a.why, g_log.c_str());
    }
}

int main(void) {
    llama_log_set(test_log, nullptr);
    llama_backend_init();

    if (!make_fixtures()) {
        llama_backend_free();
        return 1;   // the SKIP above is the message
    }

    test_stock_identity();
    test_slots();
    test_pass_api();
    test_loader_contract();

    if (n_failed) {
        printf("qwen35-loop: %d assertions failed\n", n_failed);
    }
    llama_backend_free();
    return n_failed == 0 ? 0 : 1;
}
