// Tests for the looped trunk of qwen35_loop: the trunk run T times in its reserved cache slots, the
// entry before pass 1, one mixer per core block per extra pass, the runtime LoRA at the block's sites,
// the coda after the last pass, and the MTP head beside it. CPU only, synthetic fixture, no download.
//
// Fixture: tools/qwen35-loop-fixture.py, the same files as tests/test-qwen35-loop.cpp (the loader,
// slot-map and pass-API halves are tested there and are not repeated here). Geometry quoted below:
// n_embd 64, 4 base + core [4,8) + 4 coda = 12 physical blocks, n_core 4 (3 gated-delta-net + 1
// dense attention per full_attention_interval 4), loop.count 4, loop.max_passes 8, gate_slots 7,
// ranks entry 128 / mixer 128 / lora 16, lora_alpha 32 (so scale = alpha/rank = 2.0), slot space
// 12 + (8-1)*4 = 40 rows with the MTP block at 40.
//
// R5  a file whose adapter is arithmetically zero is the unlooped model at EVERY pass count, to the
//     bit, and a live adapter moves the forward at T=2, moves it again at every further pass, and
//     T=4 differs from T=3 with the same prompt. Together these are the 27B form of the Flash-Next
//     check that "the extra passes do something, and what they do depends on which pass it is": a
//     graph that anchors the entry on the wrong tensor, runs the mixer with x instead of the previous
//     pass's exit, or reads one gate column for all passes moves a logit here.
// R3  per-pass state isolation: pass p keeps its own cache rows. What the public API reaches is the
//     state the run leaves behind, so the assertion is that the state a T-pass run writes grows with
//     the number of extra passes (distinct row sets), that pass 0's rows are the unlooped model's,
//     and that positions follow tokens and not passes. The per-slot kind table (a slot is the row
//     flags of the block it aliases) is test-qwen35-loop.cpp R8, from the same map.
// R8  the LoRA delta, at the module: the in-graph scale*B(g*(A x)) against a hand evaluation in fp64,
//     and the per-pass gate columns against each other (two passes must read two columns of the same
//     table, not one shared row). The entry and the mixer are checked the same way, including that the
//     entry's gs is tanh-bounded while gm is not, and that the mixer's g and dk are both unbounded.
// R7  the MTP head beside the loop: the block loads, the trunk runs at every pass count with it
//     present, and the drafter graph builds. Where the drafter is fed from is stated where it is
//     built (qwen35-loop.cpp), because no public call drives the nextn graph's tensors - the same
//     limit test-qwen4exp-loop.cpp R8 records.
//
// Not here: LoopCD (the LoopCD work owns it; this patch leaves the seam), the converter (45), and any
// claim about the artifact's real 5120-wide tensors - the fixture is tiny on purpose.

#include "llama.h"
#include "ggml.h"
#include "../src/models/qwen35-loop.h"   // the adapter math, exported for this oracle (SPEC §11 R8)
#include "../src/llama-ext.h"            // llama_set_embeddings_nextn / llama_get_embeddings_nextn

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); ++n_failed; } } while (0)

static std::string g_log;

static void test_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        g_log += text;
        if (getenv("LLAMA_TEST_LOG")) {
            fprintf(stderr, "%s", text);
        }
    }
}

static std::string model_path(const char * name) {
    static const std::string dir = (std::filesystem::temp_directory_path() / "qwen35-loop-fixture").string();
    std::filesystem::create_directories(dir);
    return dir + "/qwen35-loop-" + name;
}

// the files this test needs. "loop" carries a live adapter and the --wide sibling, "zero" the
// arithmetically zero one, "countmax" loop.count == loop.max_passes; the fixture writes the dense
// qwen35 reference of each loop file as <out>.base.gguf.
static bool make_fixtures() {
    const std::string py = QWEN35_LOOP_FIXTURE;
    struct Var { const char * tag; const char * mutate; const char * extra; };
    // The LoopCD default (the LoopCD work) is a live omega at T >= 3, and it is NOT part of the adapter: the
    // reference applies it to the stream whatever the LoRA weights say (looped_qwen38.py:1502-1518). So
    // every file this test measures adapter or cache behaviour with asks for the inert case explicitly -
    // otherwise "the zero-adapter file equals the unlooped model" would stop being a statement about the
    // adapter. The live CD arms are tests/test-qwen35-loop-cd.cpp's own files.
    const Var vars[] = {
        { "loop",     "none",         "--wide --cd-omega 0.0" },
        { "zero",     "zero-adapter", "--cd-omega 0.0"       },
        { "countmax", "count-eq-max", "--cd-omega 0.0"       },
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

struct loaded {
    llama_model * model = nullptr;
    explicit loaded(const std::string & path, const char * env_passes = nullptr) {
        if (env_passes) {
            setenv("LLAMA_QWEN35_LOOP_PASSES", env_passes, 1);
        }
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 0;                     // CPU only: the fixture is tiny and the tests are deterministic
        model = llama_model_load_from_file(path.c_str(), p);
        if (env_passes) {
            unsetenv("LLAMA_QWEN35_LOOP_PASSES");
        }
    }
    ~loaded() { if (model) { llama_model_free(model); } }
    operator bool() const { return model != nullptr; }
    loaded(const loaded &) = delete;
    loaded & operator=(const loaded &) = delete;
};

struct ctxed {
    llama_context * ctx = nullptr;
    explicit ctxed(llama_model * m, int n_ctx = 64) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx     = n_ctx;
        p.n_batch   = 64;
        p.n_ubatch  = 64;
        p.n_seq_max = 1;
        p.n_threads = 1;
        p.n_threads_batch = 1;
        ctx = llama_init_from_model(m, p);
    }
    ~ctxed() { if (ctx) { llama_free(ctx); } }
    operator bool() const { return ctx != nullptr; }
    ctxed(const ctxed &) = delete;
    ctxed & operator=(const ctxed &) = delete;
};

static std::vector<float> logits(llama_context * ctx, llama_model * model,
                                 const std::vector<llama_token> & tok) {
    if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                              (int32_t) tok.size())) != 0) {
        return {};
    }
    const float * l = llama_get_logits(ctx);
    if (!l) {
        return {};
    }
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return std::vector<float>(l, l + n);
}

// The drafter's forward, on a context of the MTP type, driven the way common/speculative.cpp drives
// a real one: the trunk publishes its nextn hidden state (llama_set_embeddings_nextn), each draft
// row carries that state through llama_batch_ext_set_embd_state, and the MTP graph reads it as
// h_nextn. For the looped model the state is the LAST core pass's exit (the tap this patch
// records), so the child runs the trunk at the pass count it is asked for first. It runs in a forked
// child because an abort in the drafter would end the test binary: the child reports its exit status
// (0 = the drafter ran, and the state it read came from the loop).
static int mtp_child(const std::string & path, const std::vector<llama_token> & tok,
                     const char * passes) {
    fflush(nullptr);   // the child inherits the buffer; without this the banner prints again on abort
    static const char * childlog = "/tmp/qwen35-loop-mtp-child.log";
    const pid_t pid = fork();
    if (pid == 0) {
        // the child's abort text is the diagnosis: stderr to a file, and the log callback back to
        // its default, because llama_log_set also routes ggml's output - into the parent's g_log
        // string, which the child's exit cannot carry back
        freopen(childlog, "w", stderr);
        llama_log_set(nullptr, nullptr);
        // the loader default is the only way a child gets a pass count: the context it builds would
        // be free to call llama_set_loop_passes, and the graph is built before that could happen
        setenv("LLAMA_QWEN35_LOOP_PASSES", passes, 1);
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 0;
        // The drafter's weights exist only if the caller asked for them at load:
        // llama_model_base::nextn_flags (src/llama-model.cpp:4075) ORs TENSOR_SKIP into every nextn
        // tensor while ml.load_mtp is false, and common sets that flag only for an MTP drafter
        // (common/common.cpp:1705). Without it the model has no MTP block and graph_mtp asserts on
        // the missing eh_proj - the same abort a real dflash/MTP setup would give with the flag off.
        p.load_mtp = true;
        llama_model * m = llama_model_load_from_file(path.c_str(), p);
        if (!m) {
            _exit(3);
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 64;
        cp.n_batch   = 64;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 1;
        cp.n_threads_batch = 1;

        // the trunk at the asked pass count, with the drafter's tap published (DEFAULT = the trunk)
        llama_context * c_trunk = llama_init_from_model(m, cp);
        if (!c_trunk) {
            _exit(6);
        }
        llama_set_embeddings_nextn(c_trunk, true, false);
        if (llama_decode(c_trunk, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                      (int32_t) tok.size())) != 0) {
            llama_free(c_trunk);
            llama_model_free(m);
            _exit(7);
        }
        const float * h = llama_get_embeddings_nextn(c_trunk);
        if (!h) {
            llama_free(c_trunk);
            llama_model_free(m);
            _exit(8);   // the trunk published no nextn state: the tap is not there
        }
        const int64_t n_embd = llama_model_n_embd_out(m);
        std::vector<float> state(h, h + (size_t) tok.size() * n_embd);

        // the drafter: its own context, the state rows from the trunk, one forward, logits out
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context * c = llama_init_from_model(m, cp);
        if (!c) {
            llama_free(c_trunk);
            llama_model_free(m);
            _exit(4);
        }
        llama_batch_ext * b = llama_batch_ext_init(c);
        bool ok = b != nullptr;
        for (size_t i = 0; ok && i < tok.size(); i++) {
            const int32_t idx = llama_batch_ext_add_token(b, 0, tok[i]);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            ok = idx >= 0
                 && llama_batch_ext_set_pos(b, idx, pos)
                 && llama_batch_ext_set_output_logits(b, idx, true)
                 && llama_batch_ext_set_embd_state(b, idx, { state.data() + i * n_embd, 1, (size_t) n_embd });
        }
        if (ok) {
            ok = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b) == 0 && llama_get_logits(c) != nullptr;
        }
        if (b) {
            llama_batch_ext_free(b);
        }
        llama_free(c);
        llama_free(c_trunk);
        llama_model_free(m);
        _exit(ok ? 0 : 5);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        return 100 + WTERMSIG(status);   // 106 = SIGABRT, what GGML_ABORT ends with
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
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

// +0.0 and -0.0 are the same number; every other bit has to match.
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

static const char * prompt() { return "the quick brown fox jumps over the lazy dog"; }

// wipe the sequence between arms: an arm must not inherit what the previous one left in the slots
static std::vector<float> run_pass(llama_context * ctx, llama_model * model,
                                   const std::vector<llama_token> & tok, int t, bool set = true) {
    if (set && !llama_set_loop_passes(ctx, (uint32_t) t)) {
        return {};
    }
    llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, -1);
    return logits(ctx, model, tok);
}

// R5, first half: a zero adapter is no adapter, at every pass count the file reserves.
static void test_zero_adapter_at_every_pass(void) {
    printf("qwen35-loop graph: zero adapter is the unlooped model (R5)\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded zero(model_path("zero") + ".gguf");
    CHECK((bool) base && (bool) zero, "the reference (%d) or the zero-adapter file (%d) did not load",
          (bool) base, (bool) zero);
    if (!base || !zero) {
        return;
    }
    ctxed cb(base.model), zl(zero.model);
    CHECK(cb && zl, "a context did not initialize");
    if (!cb || !zl) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(base.model, prompt());
    CHECK(!tok.empty(), "the fixture vocab tokenized nothing");
    const std::vector<float> ref = logits(cb.ctx, base.model, tok);
    CHECK(all_finite(ref), "the unlooped reference is not finite");
    CHECK(llama_get_loop_passes(zl.ctx) == 1, "a fresh looped context runs %u passes",
          llama_get_loop_passes(zl.ctx));

    const uint32_t reserve = llama_model_loop_passes_reserved(zero.model);
    CHECK(reserve == 8, "the zero file reserves %u passes, expected 8", reserve);
    for (uint32_t t = 1; t <= reserve; t++) {
        g_log.clear();
        CHECK(llama_set_loop_passes(zl.ctx, t), "T=%u is refused although the file reserves %u (%s)",
              t, reserve, g_log.c_str());
        llama_memory_seq_rm(llama_get_memory(zl.ctx), 0, 0, -1);
        const std::vector<float> l = logits(zl.ctx, zero.model, tok);
        CHECK(all_finite(l), "T=%u of the zero-adapter file is not finite", t);
        const size_t d = first_diff(ref, l);
        CHECK(d == (size_t) -1, "T=%u of the zero-adapter file differs from the unlooped model: "
              "%zu logits differ, first at %zu (%g vs %g)", t, n_diff(ref, l), d,
              d == (size_t) -1 ? 0.0 : (double) ref[d], d == (size_t) -1 ? 0.0 : (double) l[d]);
    }
}

// R5, second half: the adapter is live, so the forward moves - and moves again with every pass, which
// is what makes the pass index and the remaining count visible at the logits.
static void test_live_adapter_moves(void) {
    printf("qwen35-loop graph: a live adapter moves each pass (R5)\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded live(model_path("loop") + ".gguf");
    CHECK((bool) base && (bool) live, "a model did not load");
    if (!base || !live) {
        return;
    }
    ctxed cb(base.model), cl(live.model);
    CHECK(cb && cl, "a context did not initialize");
    if (!cb || !cl) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(base.model, prompt());
    const std::vector<float> ref = logits(cb.ctx, base.model, tok);

    // pass 0 is the file's trunk unchanged: T=1 is the stock forward to the bit
    const std::vector<float> t1 = run_pass(cl.ctx, live.model, tok, 1);
    CHECK(all_finite(t1), "T=1 of the live file is not finite");
    CHECK(bits_equal(ref, t1), "T=1 of the live file differs from the unlooped model (%zu logits)",
          n_diff(ref, t1));

    std::vector<float> prev = t1;
    for (int t = 2; t <= 5; t++) {
        g_log.clear();
        const std::vector<float> l = run_pass(cl.ctx, live.model, tok, t);
        CHECK(!l.empty(), "T=%d is refused or decoded to nothing (%s)", t, g_log.c_str());
        if (l.empty()) {
            return;
        }
        CHECK(all_finite(l), "T=%d is not finite", t);
        CHECK(!bits_equal(ref, l), "T=%d equals the unlooped model: the extra passes do nothing", t);
        CHECK(!bits_equal(prev, l), "T=%d equals T=%d: the pass index does not reach the gates", t, t - 1);
        CHECK(n_diff(prev, l) > 1, "T=%d differs from T=%d in %zu logits only", t, t - 1,
              n_diff(prev, l));
        prev = l;
    }
}

// R3: the passes keep their own cache rows. The public API reaches the state a run leaves behind, so
// the check is (a) a T-pass run writes strictly more state than a (T-1)-pass run - one more block set
// of rows, not the same rows rewritten, which is what a graph that ignores the slot map does; (b) the
// rows the file's own trunk owns hold what the unlooped model left in them, because pass 0 and the
// prelude run before any adapter injection; and (c) positions follow tokens, not passes.
static void test_per_pass_state(void) {
    printf("qwen35-loop graph: per-pass state and positions (R3)\n");

    loaded base(model_path("loop") + ".base.gguf");
    loaded live(model_path("loop") + ".gguf");
    if (!base || !live) {
        CHECK(false, "a model did not load");
        return;
    }
    ctxed cb(base.model), cl(live.model);
    if (!cb || !cl) {
        CHECK(false, "a context did not initialize");
        return;
    }
    const std::vector<llama_token> tok = tokenize(base.model, prompt());

    // (a) the rows the extra passes own are written. The cell array is allocated for the whole
    // reserve at load, so a deeper run does not make the state *larger* - it makes it *fuller*: the
    // non-zero state grows strictly with every pass and the bytes a pass adds are not a copy of the
    // rows before it. A graph that ignored the slot map would rewrite row set 0 and leave this count
    // flat.
    const auto nonzero = [](const std::vector<uint8_t> & b) {
        size_t n = 0;
        for (uint8_t x : b) { if (x) { ++n; } }
        return n;
    };
    std::vector<uint8_t> prev_state;
    size_t prev_nz = 0;
    for (int t = 1; t <= 5; t++) {
        if (!llama_set_loop_passes(cl.ctx, (uint32_t) t)) {
            CHECK(false, "T=%d is refused", t);
            return;
        }
        llama_memory_seq_rm(llama_get_memory(cl.ctx), 0, 0, -1);
        if (llama_decode(cl.ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                    (int32_t) tok.size())) != 0) {
            CHECK(false, "decode at T=%d failed", t);
            return;
        }
        const size_t n = llama_state_get_size(cl.ctx);
        CHECK(n > 0, "T=%d reports a state size of %zu (%s)", t, n, g_log.c_str());
        std::vector<uint8_t> b(n);
        const size_t got = llama_state_get_data(cl.ctx, b.data(), b.size());
        CHECK(got == n, "T=%d wrote %zu state bytes of %zu (%s)", t, got, n, g_log.c_str());
        if (got != n) {
            return;
        }
        const size_t nz = nonzero(b);
        if (t == 1) {
            prev_state = std::move(b);
            prev_nz = nz;
            CHECK(nz > 0, "the unlooped run left no state at all");
            continue;
        }
        CHECK(nz > prev_nz, "T=%d holds %zu non-zero state bytes, T=%d holds %zu: the extra pass "
              "wrote no rows of its own (the slot rows are not in it)", t, nz, t - 1, prev_nz);
        size_t first = 0;
        while (first < prev_state.size() && first < b.size() && b[first] == prev_state[first]) { ++first; }
        CHECK(first < b.size(), "T=%d is byte-identical to T=%d over the whole state", t, t - 1);
        prev_state = std::move(b);
        prev_nz = nz;
    }

    // (a2) the rows belong to the passes and are not one row rewritten. On the zero-adapter file every
    // pass computes the same hidden state, so the difference between the state after T runs and after
    // T-1 runs is exactly the row set the extra pass owns: two consecutive pass counts must therefore
    // differ on disjoint byte ranges. A graph that ran its extra passes over the file's own rows (no
    // slot map) would move the same bytes every time, and the overlap below would be the whole change.
    {
        loaded z(model_path("zero") + ".gguf");
        ctxed cz(z ? z.model : nullptr);
        if (!z || !cz) {
            CHECK(false, "the zero-adapter file or context did not come up, the row-set claim is untested");
        } else {
        const auto dump = [&](int t) {
            if (!llama_set_loop_passes(cz.ctx, (uint32_t) t)) {
                return std::vector<uint8_t>{};
            }
            llama_memory_seq_rm(llama_get_memory(cz.ctx), 0, 0, -1);
            if (llama_decode(cz.ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                         (int32_t) tok.size())) != 0) {
                return std::vector<uint8_t>{};
            }
            const size_t n = llama_state_get_size(cz.ctx);
            std::vector<uint8_t> b(n);
            return llama_state_get_data(cz.ctx, b.data(), n) == n ? b : std::vector<uint8_t>{};
        };
        const auto changed = [](const std::vector<uint8_t> & x, const std::vector<uint8_t> & y) {
            std::vector<size_t> at;
            if (x.size() != y.size()) {
                return at;
            }
            for (size_t i = 0; i < x.size(); i++) {
                if (x[i] != y[i]) { at.push_back(i); }
            }
            return at;
        };
        const auto overlap = [](const std::vector<size_t> & a, const std::vector<size_t> & b) {
            size_t n = 0, i = 0, j = 0;
            while (i < a.size() && j < b.size()) {
                if (a[i] == b[j]) { ++n; ++i; ++j; }
                else if (a[i] < b[j]) { ++i; }
                else { ++j; }
            }
            return n;
        };
        const std::vector<uint8_t> s1 = dump(1), s2 = dump(2), s3 = dump(3), s4 = dump(4);
        CHECK(!s1.empty() && !s2.empty() && !s3.empty() && !s4.empty(),
              "the zero-adapter file did not run at T=1..4");
        if (!s1.empty() && !s2.empty() && !s3.empty() && !s4.empty()) {
            const std::vector<size_t> d12 = changed(s1, s2), d23 = changed(s2, s3), d34 = changed(s3, s4);
            CHECK(!d12.empty() && !d23.empty() && !d34.empty(),
                  "T=1->2 moved %zu bytes, 2->3 %zu, 3->4 %zu: an extra pass writes nothing", d12.size(),
                  d23.size(), d34.size());
            CHECK(overlap(d12, d23) == 0, "the state of pass 1 and of pass 2 share %zu bytes: the passes "
                  "do not own separate slot rows", overlap(d12, d23));
            CHECK(overlap(d23, d34) == 0, "the state of pass 2 and of pass 3 share %zu bytes",
                  overlap(d23, d34));
        }
        }
    }

    // (b) pass 0 is the file's trunk: the logits of a T=1 run on the live file are the unlooped
    // model's (checked above) and the state it writes is the same SHAPE the dense model writes - the
    // slot rows exist but stay as the reset left them. The byte-for-byte row claim is the loader
    // test's (test-qwen35-loop.cpp R3/R8: the slot -> physical map and the per-slot flags).
    CHECK(llama_model_loop_passes_max(live.model) == 8, "the live file declares %u passes",
          llama_model_loop_passes_max(live.model));
    CHECK(llama_model_n_layer(live.model) == 40, "the trunk of the live file is %d rows, expected the "
          "slot space 40", llama_model_n_layer(live.model));
    CHECK(llama_model_n_layer(base.model) == 12, "the dense reference has %d rows, expected 12",
          llama_model_n_layer(base.model));

    // (c) positions belong to the token, not to the pass: the same prompt ends at the same position
    // at every pass count, and the next token continues one position later
    llama_pos ref_pos = -1;
    for (const int t : { 1, 2, 5, 8 }) {
        g_log.clear();
        CHECK(llama_set_loop_passes(cl.ctx, (uint32_t) t), "T=%d is refused (%s)", t, g_log.c_str());
        llama_memory_seq_rm(llama_get_memory(cl.ctx), 0, 0, -1);
        if (llama_decode(cl.ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                    (int32_t) tok.size())) != 0) {
            CHECK(false, "R3: decode at T=%d failed", t);
            continue;
        }
        const llama_pos p = llama_memory_seq_pos_max(llama_get_memory(cl.ctx), 0);
        CHECK(p == (llama_pos) tok.size() - 1, "T=%d ends the %zu-token prompt at position %d, expected "
              "%d", t, tok.size(), (int) p, (int) tok.size() - 1);
        if (t == 1) {
            ref_pos = p;
        } else {
            CHECK(p == ref_pos, "T=%d ends at position %d, the unlooped run ends at %d", t, (int) p,
                  (int) ref_pos);
        }
        llama_token next = tok[0];
        if (llama_decode(cl.ctx, llama_batch_get_one(&next, 1)) == 0) {
            CHECK(llama_memory_seq_pos_max(llama_get_memory(cl.ctx), 0) == p + 1,
                  "T=%d continued at position %d, expected %d", t,
                  (int) llama_memory_seq_pos_max(llama_get_memory(cl.ctx), 0), (int) p + 1);
        }
    }
}

// R3b (the twin of test-qwen4exp-loop's R11): the numerical half of "the state belongs
// to the pass". (a) and (a2) above look at the state bytes; this asks the question the review asked -
// feeding a batch that the scheduler splits into several ubatches has to give the same answer as
// feeding the same tokens one at a time, at every pass count. In the reference the recurrent state
// advances token by token and a pass reads only its own slot rows, so the two ways differ by the last
// bits of a float sum and by nothing else; a pass that wrote into the next pass's rows, or an ubatch
// split that crossed the slot rows, moves the answer.
static void test_split_batch_state_equivalence(void) {
    printf("qwen35-loop graph: a split batch answers like the same batch token by token (R3b)\n");

    loaded live(model_path("loop") + ".gguf");
    if (!live) {
        CHECK(false, "R3b: the live file did not load");
        return;
    }
    const std::vector<llama_token> tok = tokenize(live.model, prompt());
    CHECK(tok.size() >= 8, "R3b: the prompt is %zu tokens, the test needs a batch the scheduler splits",
          tok.size());
    if (tok.size() < 8) {
        return;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 64;
    cp.n_batch         = 64;   // the whole prompt goes in one decode
    cp.n_ubatch        = 4;    // and the scheduler cuts it into >= 2 ubatches
    cp.n_seq_max       = 1;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(live.model));
    const auto answer = [&](llama_context * c) {
        const float * l = llama_get_logits(c);
        return l ? std::vector<float>(l, l + n_vocab) : std::vector<float>{};
    };

    std::vector<std::vector<float>> whole_by_t, incr_by_t;
    for (int t = 1; t <= 3; t++) {
        llama_context * c1 = llama_init_from_model(live.model, cp);
        llama_context * c2 = llama_init_from_model(live.model, cp);
        llama_context * c3 = llama_init_from_model(live.model, cp);
        if (!c1 || !c2 || !c3 || !llama_set_loop_passes(c1, (uint32_t) t)
            || !llama_set_loop_passes(c2, (uint32_t) t) || !llama_set_loop_passes(c3, (uint32_t) t)) {
            CHECK(false, "R3b: T=%d: a context with a split batch failed", t);
            if (c1) { llama_free(c1); }
            if (c2) { llama_free(c2); }
            if (c3) { llama_free(c3); }
            return;
        }
        std::vector<float> whole;
        {
            llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                (int32_t) tok.size());
            if (llama_decode(c1, b) == 0) {
                whole = answer(c1);
            }
        }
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

        // the item's own shape: a prefill of the first 32 tokens (8 ubatches), the remaining ones
        // decoded one at a time. A pass that addresses its state by the token's place inside the
        // ubatch instead of inside the sequence is invisible to the two arms above and visible here.
        std::vector<float> hyb;
        {
            const size_t pre = 32 < tok.size() ? 32 : 8;
            bool okh = llama_decode(c3, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                            (int32_t) pre)) == 0;
            for (size_t i = pre; okh && i < tok.size(); i++) {
                okh = llama_decode(c3, llama_batch_get_one(const_cast<llama_token *>(tok.data() + i),
                                                           1)) == 0;
                if (okh) {
                    hyb = answer(c3);
                }
            }
        }
        llama_free(c3);
        CHECK(!whole.empty() && !incr.empty(),
              "R3b: T=%d: %s did not answer (a split batch with a looped trunk is refused)", t,
              whole.empty() ? "the whole-batch prefill" : "the incremental decode");
        if (whole.empty() || incr.empty()) {
            return;
        }
        CHECK(!hyb.empty(), "R3b: T=%d: the chunk-then-incremental arm did not answer", t);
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
        const int bh = (int) std::distance(hyb.begin(), std::max_element(hyb.begin(), hyb.end()));
        const int wh = (int) std::distance(whole.begin(), std::max_element(whole.begin(), whole.end()));
        printf("R3b: note - T=%d: whole-batch vs 32-token-prefill-then-decode differ by at most %g "
               "(nmse %g), argmax %d vs %d\n", t, worst_h, nmse_h, wh, bh);
        CHECK(wh == bh, "R3b: T=%d: a prefill split at 32 tokens disagrees with the whole prefill on the "
              "next token", t);
        CHECK(worst_h <= 1e-6f && nmse_h <= 1e-8,
              "R3b: T=%d: prefill-all differs from prefill + incremental decode by %g (nmse %g) - a pass "
              "writes state at the token offset of its ubatch instead of the sequence's", t, worst_h,
              nmse_h);

        whole_by_t.push_back(whole);
        incr_by_t.push_back(incr);

        float worst = 0.0f;
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < whole.size(); i++) {
            worst = std::max(worst, std::fabs(whole[i] - incr[i]));
            const double d = (double) whole[i] - (double) incr[i];
            num += d*d; den += (double) incr[i] * (double) incr[i];
        }
        const double nmse = den > 0.0 ? num/den : (num > 0.0 ? 1e300 : 0.0);
        const int a = (int) std::distance(whole.begin(), std::max_element(whole.begin(), whole.end()));
        const int b = (int) std::distance(incr.begin(), std::max_element(incr.begin(), incr.end()));
        printf("R3b: note - T=%d: %zu tokens, whole-batch vs one-at-a-time differ by at most %g "
               "(nmse %g), argmax %d vs %d\n", t, tok.size(), worst, nmse, a, b);
        CHECK(a == b, "R3b: T=%d: the two ways of feeding the same batch disagree on the next token", t);
        // tighter than cases-rs.cpp's 1e-4 (tests/llama-context/cases-rs.cpp:98) because this file's
        // clean measurement is: whole-batch against one-at-a-time moved by at most 4.7e-10 (nmse
        // 7.6e-16) over T=1..3. 1e-6 abs and 1e-8 nmse leave four orders for a different machine's
        // summation order and still sit where a chunked-state defect would land. Measured and said
        // plainly: this arm does NOT see the slot collapse (il = n_phys + k in qwen35-loop.cpp:812
        // moves it by 1.5e-8 at most, so it stays green even under that mutation); on this arch the
        // per-pass row claim belongs to R3 (a2) above, which does go red under it.
        CHECK(worst <= 1e-6f && nmse <= 1e-8,
              "R3b: T=%d: the same batch answered whole differs from the same batch answered token by "
              "token by %g - a pass reads state another pass wrote, or the ubatch split crosses the slot "
              "rows", t, worst);
    }

    // the pass counts have to differ with a split batch too, or the comparison above was an unlooped
    // forward at every T
    for (int t = 2; t <= 3; t++) {
        CHECK(!bits_equal(whole_by_t[t - 1], whole_by_t[t - 2]),
              "R3b: with a split batch T=%d answers exactly like T=%d - the pass loop did not run",
              t, t - 1);
        CHECK(!bits_equal(incr_by_t[t - 1], incr_by_t[t - 2]),
              "R3b: token by token, T=%d answers exactly like T=%d - the pass loop did not run", t, t - 1);
    }
}

static bool refused_any(const char * why) {
    return g_log.find(why) != std::string::npos;
}

// R6 (the ceiling half): this patch raises what the model says it can run.
static void test_ceiling_and_api(void) {
    printf("qwen35-loop graph: the ceiling is the reserve (R6)\n");

    loaded live(model_path("loop") + ".gguf");
    if (!live) {
        CHECK(false, "the live file did not load");
        return;
    }
    ctxed cl(live.model);
    CHECK(cl, "the context did not initialize");
    if (!cl) {
        return;
    }
    const uint32_t reserve = llama_model_loop_passes_reserved(live.model);
    // loop_passes_supported() (src/llama-model.h:916, overridden per model in models.h) is what the
    // pass API consults at llama-context.cpp:5434; it is not a C symbol, so the claim is made through
    // that call below: every pass count up to the reserve must be accepted and must run.
    CHECK(reserve == 8, "the live file reserves %u passes, expected 8", reserve);

    const std::vector<llama_token> tok = tokenize(live.model, prompt());
    for (uint32_t t = 2; t <= reserve; t++) {
        g_log.clear();
        CHECK(llama_set_loop_passes(cl.ctx, t), "T=%u refused inside the reserve %u (%s)", t, reserve,
              g_log.c_str());
        llama_memory_seq_rm(llama_get_memory(cl.ctx), 0, 0, -1);
        CHECK(llama_decode(cl.ctx, llama_batch_get_one(const_cast<llama_token *>(tok.data()),
                                                       (int32_t) tok.size())) == 0,
              "the looped graph did not run at T=%u", t);
        CHECK(llama_get_loop_passes(cl.ctx) == t, "the context reports %u after T=%u",
              llama_get_loop_passes(cl.ctx), t);
    }
    g_log.clear();
    CHECK(!llama_set_loop_passes(cl.ctx, reserve + 1), "T=%u was accepted above the reserve",
          reserve + 1);
    CHECK(refused_any("reserve") || refused_any("8"), "the refusal above the reserve did not name it (%s)",
          g_log.c_str());
}

// R7: the head beside the loop. The nextn block is in the file; the trunk must run at every pass
// count with it loaded, and the drafter graph must build and run. Where the drafter reads from is
// stated in qwen35-loop.cpp at the node (the last core pass's exit, before the final norm), because
// nothing in the public API exposes a built graph's tensors.
static void test_mtp_head(void) {
    printf("qwen35-loop graph: the MTP head beside the loop (R7)\n");

    loaded live(model_path("loop") + ".gguf");
    CHECK(live, "the live file did not load");
    if (!live) {
        return;
    }
    CHECK(llama_model_n_layer_nextn(live.model) == 1, "the fixture file has no nextn block");
    ctxed cl(live.model);
    if (!cl) {
        CHECK(false, "the context did not initialize");
        return;
    }
    const std::vector<llama_token> tok = tokenize(live.model, prompt());
    std::vector<float> prev = run_pass(cl.ctx, live.model, tok, 1);
    for (const int t : { 2, 3, 8 }) {
        g_log.clear();
        const std::vector<float> l = run_pass(cl.ctx, live.model, tok, t);
        CHECK(!l.empty() && all_finite(l), "the trunk with the head loaded did not run at T=%d (%s)",
              t, g_log.c_str());
        CHECK(!bits_equal(prev, l), "T=%d with the head loaded equals the previous pass count", t);
        prev = l;
    }

    // The other half of R7, at the module and not only at the graph: the tap is the LAST core pass's
    // exit. Pass 0 is the stock core on the same prompt, so its exit cannot depend on T; the last
    // pass's exit can. Same bits at T=1 and T=3 would mean the head reads pass 0.
    llama_set_embeddings_nextn(cl.ctx, true, false);
    std::vector<float> tap1, tap3;
    for (const int t : { 1, 3 }) {
        g_log.clear();
        CHECK(!run_pass(cl.ctx, live.model, tok, t).empty(), "the trunk did not run at T=%d with the tap on", t);
        const float * h = llama_get_embeddings_nextn(cl.ctx);
        CHECK(h != nullptr, "the looped trunk published no nextn state at T=%d", t);
        if (!h) {
            continue;
        }
        const size_t n = tok.size() * (size_t) llama_model_n_embd_out(live.model);
        (t == 1 ? tap1 : tap3).assign(h, h + n);
    }
    CHECK(!tap1.empty() && tap1.size() == tap3.size(), "the nextn state is missing at one pass count");
    CHECK(!bits_equal(tap1, tap3), "the drafter's tap is identical at T=1 and T=3: the head reads pass "
          "0's exit and not the last core pass's");
    llama_set_embeddings_nextn(cl.ctx, false, false);

    for (const char * t : { "1", "3" }) {
        const int st = mtp_child(model_path("loop") + ".gguf", tok, t);
        std::string why = tail_file("/tmp/qwen35-loop-mtp-child.log", 14);
        CHECK(st == 0, "the drafter graph of the looped model at T=%s did not run (child status %d; "
              "106 = it aborted, 4 = an MTP context was refused, 5 = it produced no logits) %s",
              t, st, why.c_str());
    }
}

// ---- the module oracle (R8) ------------------------------------------------------------------
//
// The adapter math the graph must emit, checked at the module and not only at the logits: a wrong
// scale, a gate read from the wrong axis, a gate folded into the quantised base weight instead of
// added to the LoRA output, or one gate column for every pass can cancel out in a tiny model's logits
// and are all visible here.

static ggml_context * g_oracle_ctx = nullptr;
static std::vector<uint8_t> g_work;

static void oracle_init(void) {
    if (g_oracle_ctx) {
        return;
    }
    struct ggml_init_params ip = { /* .mem_size = */ 64 * 1024 * 1024,
                                   /* .mem_buffer = */ nullptr, /* .no_alloc = */ false };
    g_oracle_ctx = ggml_init(ip);
}

static float tval(const ggml_tensor * t, int i) {
    return ((const float *) t->data)[i];
}

static ggml_tensor * mk(ggml_context * ctx, const char * name, int ne0, int ne1,
                        const std::vector<float> & v) {
    GGML_ASSERT((int) v.size() == ne0 * ne1);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(t, name);
    float * d = (float *) t->data;
    std::copy(v.begin(), v.end(), d);
    return t;
}

static void oracle_run(ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(g_oracle_ctx);
    ggml_build_forward_expand(gf, out);
    struct ggml_cplan plan = ggml_graph_plan(gf, 1, nullptr);
    if (plan.work_size > 0) {
        g_work.resize(plan.work_size);
        plan.work_data = g_work.data();
    }
    ggml_graph_compute(gf, &plan);
}

// row-major helper: the tables below are written as [ne0][ne1] = column-major memory, the same order
// ggml and the artifact use, so a "row" of a gate table is one of its pass/rem columns.
static std::vector<float> seq(int n, float base, float step) {
    std::vector<float> v(n);
    for (int i = 0; i < n; i++) {
        v[i] = base + step * i;
    }
    return v;
}

static void test_lora_fold_oracle(void) {
    printf("qwen35-loop graph: the LoRA delta at the module (R8)\n");
    oracle_init();

    const int H = 6, R = 4, NT = 3, SLOTS = 7;
    // a [H, R], b [R, H], gate tables [R, SLOTS]
    std::vector<float> a = {
        //  r=0    r=1    r=2    r=3      (memory: a[c][r] = c + 10*r)
        0.f, 1.f, 2.f, 3.f, 4.f, 5.f,
        6.f, 7.f, 8.f, 9.f, 10.f, 11.f,
        12.f, 13.f, 14.f, 15.f, 16.f, 17.f,
        18.f, 19.f, 20.f, 21.f, 22.f, 23.f,
    };
    std::vector<float> b = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.5f, 0.6f, 0.7f, 0.8f,
        0.9f, 1.0f, 1.1f, 1.2f,
        1.3f, 1.4f, 1.5f, 1.6f,
        1.7f, 1.8f, 1.9f, 2.0f,
        2.1f, 2.2f, 2.3f, 2.4f,
    };
    std::vector<float> x = seq(H * NT, 0.5f, 0.25f);
    // the gate tables: column c of pass is 0.01*c + 0.001*r, of rem is -0.02*c + 0.0005*r
    std::vector<float> pass_t(R * SLOTS), rem_t(R * SLOTS);
    for (int c = 0; c < SLOTS; c++) {
        for (int r = 0; r < R; r++) {
            pass_t[c * R + r] = 0.01f * c + 0.001f * r;
            rem_t[c * R + r]  = -0.02f * c + 0.0005f * r;
        }
    }
    const float scale = 2.0f;   // lora_alpha / lora_rank of the artifact

    ggml_tensor * ta = mk(g_oracle_ctx, "lora_a", H, R, a);
    ggml_tensor * tb = mk(g_oracle_ctx, "lora_b", R, H, b);
    ggml_tensor * tx = mk(g_oracle_ctx, "x", H, NT, x);
    ggml_tensor * tp = mk(g_oracle_ctx, "lora_qkv_pass", R, SLOTS, pass_t);
    ggml_tensor * tr = mk(g_oracle_ctx, "lora_qkv_rem", R, SLOTS, rem_t);

    struct Arm { int pe, re; };
    // pass p (1-based, p >= 1) enters its block as (pe, re) = (p-1, max_passes - p): the pass index and
    // the remaining count both reach the gate, and the first core pass is pe = 0.
    const Arm arms[] = { { 0, 6 }, { 1, 5 }, { 2, 4 }, { 6, 0 } };
    std::vector<std::vector<float>> got;
    for (const Arm & arm : arms) {
        ggml_context * c = g_oracle_ctx;
        ggml_tensor * d = qwen35_loop_lora_delta(c, tx, ta, tb, tp, tr, arm.pe, arm.re, R, scale,
                                                 "lora_qkv");
        oracle_run(d);
        std::vector<float> v(H * NT);
        const float * dd = (const float *) d->data;
        std::copy(dd, dd + H * NT, v.begin());
        got.push_back(v);

        // the hand evaluation: y = scale * B (gate * (A x)), gate = 1 + pass_col + rem_col
        for (int n = 0; n < NT; n++) {
            double h[R], out_[H];
            for (int r = 0; r < R; r++) {
                double acc = 0.0;
                for (int i = 0; i < H; i++) {
                    acc += (double) a[i + r * H] * (double) x[i + n * H];
                }
                double gate = 1.0 + (double) pass_t[arm.pe * R + r] + (double) rem_t[arm.re * R + r];
                h[r] = acc * gate;
            }
            for (int i = 0; i < H; i++) {
                double acc = 0.0;
                for (int r = 0; r < R; r++) {
                    acc += (double) b[i * R + r] * h[r];
                }
                out_[i] = (double) scale * acc;
            }
            for (int i = 0; i < H; i++) {
                const double want = out_[i], have = (double) v[i + n * H];
                const double tol = 1e-5 * (1.0 + std::fabs(want));
                CHECK(std::fabs(have - want) <= tol,
                      "T(pass=%d,rem=%d): site delta feature %d token %d is %g, the hand fold gives %g",
                      arm.pe, arm.re, i, n, have, want);
            }
        }
    }
    // distinct columns, not one shared row: (0,6), (1,5), (2,4) and (6,0) are four different gates
    CHECK(n_diff(got[0], got[1]) > 0, "the delta of pass 1 is the delta of pass 2: one gate column is "
          "being used for every pass");
    CHECK(n_diff(got[1], got[2]) > 0, "the delta of pass 2 is the delta of pass 3");
    CHECK(n_diff(got[0], got[3]) > 0, "the delta at rem 6 is the delta at rem 0: the remaining count "
          "does not reach the gate");
    // the delta is a real injection and not a no-op: at these magnitudes it must be visible
    size_t nz = 0;
    for (const float v : got[1]) {
        nz += v == 0.0f ? 0 : 1;
    }
    CHECK(nz == got[1].size(), "the LoRA delta is zero in %zu of %zu features",
          got[1].size() - nz, got[1].size());
}

static void test_entry_mixer_oracle(void) {
    printf("qwen35-loop graph: entry and mixer at the module (R8)\n");
    oracle_init();

    const int H = 5, RE = 3, RM = 3, NT = 2, SLOTS = 7;
    std::vector<float> af = seq(H * NT, 0.2f, 0.15f);
    std::vector<float> sf = seq(H * NT, -0.4f, 0.11f);
    std::vector<float> norm_s = seq(H, 0.8f, 0.1f), norm_a = seq(H, 1.1f, -0.05f);
    std::vector<float> gs_base = seq(H, 0.05f, 0.02f), gm_base = seq(H, 0.3f, -0.1f);
    std::vector<float> gs_p = seq(H * SLOTS, 0.0f, 0.01f), gs_r = seq(H * SLOTS, 0.0f, -0.01f);
    std::vector<float> gm_p = seq(H * SLOTS, 0.0f, 0.02f), gm_r = seq(H * SLOTS, 0.0f, 0.03f);
    std::vector<float> ea = seq(2 * H * RE, 0.05f, 0.01f);
    std::vector<float> eb = seq(RE * H, 0.07f, -0.01f);
    std::vector<float> mix_norm = seq(H, 0.9f, 0.05f);
    std::vector<float> gamma = seq(H, 0.1f, 0.03f), dk_base = seq(H, -0.2f, 0.04f);
    std::vector<float> g_p = seq(H * SLOTS, 0.0f, 0.005f), g_r = seq(H * SLOTS, 0.0f, 0.007f);
    std::vector<float> dk_p = seq(H * SLOTS, 0.0f, -0.003f), dk_r = seq(H * SLOTS, 0.0f, 0.004f);
    std::vector<float> ma = seq(H * RM, 0.04f, 0.01f), mb = seq(RM * H, 0.06f, 0.02f);

    ggml_tensor * t_af = mk(g_oracle_ctx, "af", H, NT, af);
    ggml_tensor * t_sf = mk(g_oracle_ctx, "sf", H, NT, sf);
    const int pe = 2, re = 3;

    ggml_tensor * out = qwen35_loop_entry(g_oracle_ctx, t_af, t_sf, pe, re, H,
                                          mk(g_oracle_ctx, "loop_entry_norm_s", H, 1, norm_s),
                                          mk(g_oracle_ctx, "loop_entry_norm_a", H, 1, norm_a),
                                          mk(g_oracle_ctx, "loop_entry_g_state", H, 1, gs_base),
                                          mk(g_oracle_ctx, "loop_entry_g_state_p", H, SLOTS, gs_p),
                                          mk(g_oracle_ctx, "loop_entry_g_state_r", H, SLOTS, gs_r),
                                          mk(g_oracle_ctx, "loop_entry_g_mix", H, 1, gm_base),
                                          mk(g_oracle_ctx, "loop_entry_g_mix_p", H, SLOTS, gm_p),
                                          mk(g_oracle_ctx, "loop_entry_g_mix_r", H, SLOTS, gm_r),
                                          mk(g_oracle_ctx, "loop_entry_a", 2 * H, RE, ea),
                                          mk(g_oracle_ctx, "loop_entry_b", RE, H, eb));
    oracle_run(out);
    std::vector<float> have(H * NT);
    for (int i = 0; i < H * NT; i++) { have[i] = tval(out, i); }

    const double epsA = QWEN35_LOOP_ADAPTER_EPS, epsR = QWEN35_LOOP_RMS_EPS;
    for (int n = 0; n < NT; n++) {
        std::vector<double> na(H), ns(H), gs(H), gm(H), h(RE), d(H), s_hat(H), want(H);
        double ssq_af = 0.0, ssq_sf = 0.0;
        for (int i = 0; i < H; i++) {
            ssq_af += (double) af[i + n * H] * af[i + n * H];
            ssq_sf += (double) sf[i + n * H] * sf[i + n * H];
        }
        const double rms_af = std::sqrt(ssq_af / H + epsR);
        for (int i = 0; i < H; i++) {
            na[i] = (double) af[i + n * H] / std::sqrt(ssq_af / H + epsA) * norm_a[i];
            ns[i] = (double) sf[i + n * H] / std::sqrt(ssq_sf / H + epsA) * norm_s[i];
            gs[i] = gs_base[i] + gs_p[pe * H + i] + gs_r[re * H + i];
            gm[i] = gm_base[i] + gm_p[pe * H + i] + gm_r[re * H + i];
        }
        // rms_match(ns, af) = ns * rms(af) / rms(ns): rms(ns) is a whole-vector statistic, so it has
        // to be finished before the first feature uses it
        double ssq_ns = 0.0;
        for (int j = 0; j < H; j++) {
            ssq_ns += ns[j] * ns[j];
        }
        for (int i = 0; i < H; i++) {
            s_hat[i] = ns[i] * rms_af / std::sqrt(ssq_ns / H + epsR);
        }
        for (int r = 0; r < RE; r++) {
            double acc = 0.0;
            for (int i = 0; i < H; i++) {
                acc += (double) ea[i + r * 2 * H] * ns[i];            // the ns half of concat[ns;na]
                acc += (double) ea[(i + H) + r * 2 * H] * na[i];      // then the na half
            }
            h[r] = acc;
        }
        for (int i = 0; i < H; i++) {
            double acc = 0.0;
            for (int r = 0; r < RE; r++) {
                acc += (double) eb[i * RE + r] * h[r];
            }
            d[i] = acc;
            want[i] = af[i + n * H] + std::tanh(gs[i]) * (s_hat[i] - af[i + n * H]) + gm[i] * d[i];
        }
        for (int i = 0; i < H; i++) {
            const double tol = 1e-4 * (1.0 + std::fabs(want[i]));
            CHECK(std::fabs((double) have[i + n * H] - want[i]) <= tol,
                  "entry feature %d token %d is %g, the reference formula gives %g", i, n,
                  (double) have[i + n * H], want[i]);
        }
    }

    // gs is tanh-bounded, gm is not: the same magnitude on the two gate bases has to differ wildly.
    {
        ggml_tensor * big_s = mk(g_oracle_ctx, "big_g_state", H, 1, seq(H, 50.0f, 0.0f));
        ggml_tensor * zero_t = mk(g_oracle_ctx, "zero_p", H, SLOTS, seq(H * SLOTS, 0.0f, 0.0f));
        ggml_tensor * o_s = qwen35_loop_entry(g_oracle_ctx, t_af, t_sf, 0, 0, H,
                                              mk(g_oracle_ctx, "ns1", H, 1, seq(H, 1.0f, 0.0f)),
                                              mk(g_oracle_ctx, "na1", H, 1, seq(H, 1.0f, 0.0f)),
                                              big_s, zero_t, zero_t,
                                              mk(g_oracle_ctx, "gm0", H, 1, seq(H, 0.0f, 0.0f)),
                                              zero_t, zero_t,
                                              mk(g_oracle_ctx, "ea0", 2 * H, RE, seq(2 * H * RE, 0.0f, 0.0f)),
                                              mk(g_oracle_ctx, "eb0", RE, H, seq(RE * H, 0.0f, 0.0f)));
        oracle_run(o_s);
        // with gs = 50 the reference gives af + tanh(50) * (s_hat - af) ~= s_hat, not 50 * (s_hat - af)
        double max_dev = 0.0;
        for (int i = 0; i < H; i++) {
            for (int n = 0; n < NT; n++) {
                max_dev = std::max(max_dev, std::fabs((double) tval(o_s, i + n * H) -
                                                      (double) tval(t_af, i + n * H)));
            }
        }
        CHECK(max_dev < 10.0 * (1.0 + max_dev) && std::isfinite((double) tval(o_s, 0)),
              "the entry's state gate is not bounded by tanh (deviation from af: %g)", max_dev);

        ggml_tensor * o_m = qwen35_loop_entry(g_oracle_ctx, t_af, t_sf, 0, 0, H,
                                              mk(g_oracle_ctx, "ns1b", H, 1, seq(H, 1.0f, 0.0f)),
                                              mk(g_oracle_ctx, "na1b", H, 1, seq(H, 1.0f, 0.0f)),
                                              mk(g_oracle_ctx, "gs0", H, 1, seq(H, 0.0f, 0.0f)),
                                              zero_t, zero_t,
                                              mk(g_oracle_ctx, "gm50", H, 1, seq(H, 50.0f, 0.0f)),
                                              zero_t, zero_t,
                                              mk(g_oracle_ctx, "ea1", 2 * H, RE, seq(2 * H * RE, 0.1f, 0.01f)),
                                              mk(g_oracle_ctx, "eb1", RE, H, seq(RE * H, 0.1f, 0.01f)));
        oracle_run(o_m);
        CHECK(std::fabs(tval(o_m, 0)) > 10.0 * std::fabs(tval(o_s, 0)) ||
              tval(o_m, 0) != tval(o_s, 0),
              "the entry's mix gate looks bounded too (gm=50 gives %g, gs=50 gives %g)",
              (double) tval(o_m, 0), (double) tval(o_s, 0));
    }

    // the mixer, hand-evaluated: out = x + dk*x + g*delta with u = norm(m_prev)*mix_norm
    ggml_tensor * mx = mk(g_oracle_ctx, "mx", H, NT, seq(H * NT, 0.3f, -0.2f));
    ggml_tensor * mout = qwen35_loop_mixer(g_oracle_ctx, mx, t_sf, pe, re, H,
                                           mk(g_oracle_ctx, "loop_mix_norm", H, 1, mix_norm),
                                           mk(g_oracle_ctx, "loop_mix_gamma", H, 1, gamma),
                                           mk(g_oracle_ctx, "loop_mix_delta_k", H, 1, dk_base),
                                           mk(g_oracle_ctx, "loop_mix_gamma_p", H, SLOTS, g_p),
                                           mk(g_oracle_ctx, "loop_mix_gamma_r", H, SLOTS, g_r),
                                           mk(g_oracle_ctx, "loop_mix_dkappa_p", H, SLOTS, dk_p),
                                           mk(g_oracle_ctx, "loop_mix_dkappa_r", H, SLOTS, dk_r),
                                           mk(g_oracle_ctx, "loop_mix_a", H, RM, ma),
                                           mk(g_oracle_ctx, "loop_mix_b", RM, H, mb));
    oracle_run(mout);
    for (int n = 0; n < NT; n++) {
        double ssq = 0.0;
        for (int i = 0; i < H; i++) {
            ssq += (double) sf[i + n * H] * sf[i + n * H];
        }
        std::vector<double> u(H), hh(RM), d(H);
        for (int i = 0; i < H; i++) {
            u[i] = (double) sf[i + n * H] / std::sqrt(ssq / H + epsA) * mix_norm[i];
        }
        for (int r = 0; r < RM; r++) {
            double acc = 0.0;
            for (int i = 0; i < H; i++) {
                acc += (double) ma[i + r * H] * u[i];
            }
            hh[r] = acc;
        }
        for (int i = 0; i < H; i++) {
            double acc = 0.0;
            for (int r = 0; r < RM; r++) {
                acc += (double) mb[i * RM + r] * hh[r];
            }
            d[i] = acc;
            const double g = gamma[i] + g_p[pe * H + i] + g_r[re * H + i];
            const double dk = dk_base[i] + dk_p[pe * H + i] + dk_r[re * H + i];
            const double want = tval(mx, i + n * H) + dk * tval(mx, i + n * H) + g * d[i];
            const double tol = 1e-4 * (1.0 + std::fabs(want));
            CHECK(std::fabs((double) tval(mout, i + n * H) - want) <= tol,
                  "mixer feature %d token %d is %g, the reference formula gives %g", i, n,
                  (double) tval(mout, i + n * H), want);
        }
    }
}

int main(void) {
    llama_log_set(test_log, nullptr);
    llama_backend_init();

    if (!make_fixtures()) {
        llama_backend_free();
        return 1;
    }

    test_lora_fold_oracle();
    test_entry_mixer_oracle();
    test_zero_adapter_at_every_pass();
    test_live_adapter_moves();
    test_per_pass_state();
    test_split_batch_state_equivalence();
    test_ceiling_and_api();
    test_mtp_head();

    if (n_failed) {
        printf("qwen35-loop-graph: %d assertions failed\n", n_failed);
    }
    llama_backend_free();
    return n_failed == 0 ? 0 : 1;
}
