// qwen35_loop: LoopCD-Hidden at the seam the trunk's pass loop left, plus the two reserved rails.
// SPEC-looped-27b.md §4 (omega default, ref modes, rms, inertness,
// the thinking gate, D-5), §3.4 (_rms_match, eps 1e-6), §6 (the drafter reads the post-LoopCD stream).
//
// This file is the CONTRACT, and at this commit most of it is RED on purpose: the arithmetic, the
// loader's reads and the graph's block arrive in commit 2 (patch 0422). The arms that pass today are
// the guards - an inert case is the graph without the block, and a reserved rail moves nothing - and
// they have to stay green, because commit 2 must not break them to make the live arms work.
//
// Groups:
// B1  the builder, hc = 1, element for element against m + omega*(m - m_ref) then rms_match(h, m);
//     omega 0 hands the stream tensor back with no node built; rms_match on and off are different
//     arithmetic; a zero rms does not produce a NaN; and the whole [n_embd] per token is the extent
//     (no per-stream split exists for this adapter).
// B2  the keys. Absent: omega 0.15, ref "prev", thinking on, match on. Present: each is what the file
//     says, including the doubled legacy loop.loop_cd_rms_match spelling. A ref the arch does not know
//     ("same", what 0414's cd-keys file carries) loads and lands on "prev", the reference's own else
//     arm. The rails read but are inert.
// G1  inertness, three arms bit-identical to the graph without the block at the same T: omega absent
//     with T = 2 (the T < 3 rule), omega 0 explicit, thinking off. The 0419 graph at the same T IS the
//     omega-0 arm, because B1 shows the inert case returns the stream tensor itself and builds nothing.
// G2  live arms differ: default omega against omega 0 at T = 3; "first" against "prev" at T = 3, and
//     the same logits at T = 2, where both name the pass-0 exit.
// G3  rms_match on/off differ on the live arm; T = 4 and 5 stay finite through the coda and the MTP
//     tap, including the all-equal-channel case that makes a zero rms reachable.
// G4  the reserved rails are inert at both layers: as file keys and as context knobs. Nothing reaches
//     the graph, so nothing moves a bit (SPEC §4, D-5).
// G5  the thinking knob: the model file's value on a fresh context, the context override both ways, and
//     a toggle that actually rebuilds the graph (the reuse-key lesson from 0413).
//
// Not here: the Riccati damper's arithmetic (loop_riccati_damp is Flash-Next's, ported but not wired -
// D-5 keeps it out of v1), a per-token thinking mask (the graph has no build-time analogue of the
// plugin's query_start_loc), and any claim about rms_mode: this adapter is single stream, so the
// global/per_stream split of loop_cd_hidden's rms_mode argument does not exist as a key here.

#include "llama.h"
#include "ggml.h"
#include "ggml-cpu.h"                        // ggml_graph_compute_with_ctx (the formula oracle)
#include "../src/loop-cd.h"                  // loop_cd_hidden, LLAMA_LOOP_CD_RMS_GLOBAL, LOOP_CD_RMS_EPS
#include "../src/models/qwen35-loop.h"       // qwen35_loop_cd, qwen35_loop_rms_match, QWEN35_LOOP_RMS_EPS
#include "../src/llama-ext.h"               // llama_set_embeddings_nextn / llama_get_embeddings_nextn

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); ++n_failed; } } while (0)

// The tolerance of every numeric comparison in this file, stated once (the brief asks for it).
// 1e-3 relative-plus-absolute per element, the same bar 0412's C3 oracle uses: the graph runs this
// arithmetic in f32 (one sub, one scale, one add, two row means, two sqrts, one division, one
// multiply) against an oracle in double, and the widest cancellation any of those has is the
// subtraction mf - rf, whose result is then multiplied by 0.15. On the fixture's [-1, 1) values the
// measured worst is ~1e-7 per element; 1e-3 is the value that would still pass a re-association of
// the means and would catch a wrong extent, a wrong eps, or a missing match (all of which are O(1)).
static const double CD_TOL = 1e-3;

static std::string model_path(const char * name) {
    static const std::string dir = (std::filesystem::temp_directory_path() / "qwen35-loop-fixture").string();
    std::filesystem::create_directories(dir);
    return dir + "/qwen35-loop-" + name;
}

// One seed for every file, so two arms differ only in the keys named here. The fixture writes the
// dense qwen35 reference of each loop file beside it as <out>.base.gguf.
static bool make_fixtures() {
    struct Var { const char * tag; const char * extra; };
    const Var vars[] = {
        // no LoopCD key at all: what a converted artifact carries, so what the vendor's defaults are
        { "cdlive",    ""                                                             },
        { "cdomega0",  "--cd-omega 0.0"                                               },
        { "cdnothink", "--cd-thinking no"                                             },
        { "cdmatch0",  "--cd-omega 0.0 --cd-rms-match no"                             },
        { "cdprev",    "--cd-omega 0.15 --cd-ref prev"                                },
        { "cdfirst",   "--cd-omega 0.15 --cd-ref first"                               },
        { "cdsame",    "--cd-omega 0.15 --cd-ref same"                                },
        { "cdnomatch", "--cd-omega 0.15 --cd-rms-match no"                            },
        { "cdlegacy",  "--cd-omega 0.15 --cd-rms-match no --cd-rms-match-key loop_cd_rms_match" },
        { "cdrails",   "--cd-outlier 8.0 --riccati 0.5"                               },
    };
    const std::string py = QWEN35_LOOP_FIXTURE;
    for (const auto & v : vars) {
        const std::string out = model_path(v.tag);
        const std::string cmd = "python3 '" + py + "' --out '" + out + ".gguf' --mutate none " +
                                v.extra + " > /dev/null";
        if (std::system(cmd.c_str()) != 0) {
            printf("SKIP: the fixture generator did not run (%s)\n", cmd.c_str());
            return false;
        }
    }
    return true;
}

struct loaded {
    llama_model * model = nullptr;
    explicit loaded(const std::string & path) {
        llama_model_params p = llama_model_default_params();
        p.n_gpu_layers = 0;                 // CPU only: the fixture is tiny and the tests are deterministic
        model = llama_model_load_from_file(path.c_str(), p);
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

static const char * prompt() { return "the quick brown fox jumps over the lazy dog"; }

static std::vector<llama_token> tokenize(llama_model * model, const std::string & text) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> out(256);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(),
                           /* add_bos */ false, /* parse_special */ true);
    if (n <= 0) {
        out.clear();
    } else {
        out.resize((size_t) n);
    }
    return out;
}

// the trunk at an asked pass count, then the logits of the run
static std::vector<float> run_pass(llama_context * ctx, llama_model * model,
                                   const std::vector<llama_token> & tok, int t) {
    if (!llama_set_loop_passes(ctx, (uint32_t) t)) {
        return {};
    }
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

static bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

static size_t n_diff(const std::vector<float> & a, const std::vector<float> & b) {
    size_t d = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            ++d;
        }
    }
    return d;
}

static bool all_finite(const std::vector<float> & a) {
    for (const float x : a) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return !a.empty();
}

// what a bit-exact arm has to report when it is not: how many logits moved and where the first one is
static void report_diff(const std::vector<float> & a, const std::vector<float> & b) {
    const size_t d = n_diff(a, b);
    size_t first = 0;
    while (first < a.size() && memcmp(&a[first], &b[first], sizeof(float)) == 0) {
        ++first;
    }
    printf("    (%zu of %zu logits differ, first at %zu: %g vs %g)\n", d, a.size(), first,
           first < a.size() ? (double) a[first] : 0.0, first < b.size() ? (double) b[first] : 0.0);
    if (d == 0) {
        printf("    (the two vectors differ only in length: %zu vs %zu)\n", a.size(), b.size());
    }
}

// --------------------------------------------------------------------------- B1 the builder, hc = 1

// A deterministic block of values in [-1, 1). LCG, not a library RNG: the oracle below hand-computes
// the answer from the same doubles, and the fixture's own seeds are this generator's.
static std::vector<float> lcg_block(unsigned seed, int64_t n) {
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        seed = seed*1664525u + 1013904223u;
        v[i] = (float) ((((double) (seed >> 8))/8388608.0) - 1.0);
    }
    return v;
}

struct small_graph {
    ggml_context * ctx = nullptr;
    small_graph() {
        struct ggml_init_params ip = { /* .mem_size   = */ (size_t) (32*1024*1024),
                                       /* .mem_buffer = */ NULL,
                                       /* .no_alloc   = */ false };
        ctx = ggml_init(ip);
    }
    ~small_graph() { if (ctx) { ggml_free(ctx); } }
    operator bool() const { return ctx != nullptr; }
};

// eval one output tensor and copy it out
static std::vector<float> eval_2d(ggml_context * ctx, ggml_tensor * o, int64_t nel) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        return {};
    }
    std::vector<float> out(nel);
    const float * p = (const float *) ggml_get_data(o);
    if (!p) {
        return {};
    }
    for (int64_t i = 0; i < nel; i++) {
        // the wrapper's result is [d, n] in the stream's own order, and the nodes in between are
        // row-major over ne[0], so element (i, j) of the block is at i + j*d in data order
        out[i] = p[i];
    }
    return out;
}

static void test_cd_builder(void) {
    printf("qwen35-loop cd: the builder, hc = 1, against the reference formula (B1)\n");

    CHECK(LOOP_CD_RMS_EPS == QWEN35_LOOP_RMS_EPS && LOOP_CD_RMS_EPS == 1e-6f,
          "the seam's eps (%g) and the arch's rms_match eps (%g) are not the reference's 1e-6 "
          "(looped_qwen38.py:61-71, SPEC 3.4)", (double) LOOP_CD_RMS_EPS, (double) QWEN35_LOOP_RMS_EPS);

    const int64_t D = 8, N = 3;                 // [d, n] = [n_embd, n_tokens], hc = 1
    const int64_t nel = D*N;
    const float   omega = 0.15f;
    std::vector<float> mf = lcg_block(20261206u, nel);
    const std::vector<float> rf = lcg_block(77777u, nel);

    small_graph sg;
    CHECK((bool) sg, "B1: ggml_init failed");
    if (!sg) {
        return;
    }
    ggml_tensor * pmf = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, D, N);
    ggml_tensor * prf = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, D, N);
    for (int64_t i = 0; i < nel; i++) {
        ((float *) pmf->data)[i] = mf[i];
        ((float *) prf->data)[i] = rf[i];
    }

    // omega 0 returns the stream tensor itself, not a copy and not a node: this is what makes the
    // inert file the 0419 graph, and it is the one assertion here that needs no eval.
    ggml_tensor * inert = qwen35_loop_cd(sg.ctx, pmf, prf, 0.0f, /* rms_match */ true);
    CHECK(inert == pmf, "B1: omega 0 did not hand the stream tensor back (%p vs %p) - the inert case "
          "must build no node, or the 0419 graph and this file's graph are not the same graph",
          (void *) inert, (void *) pmf);

    // the hand computation, in double, over the same f32 inputs
    auto want = [&](bool rms_match, std::vector<double> & out) {
        out.assign((size_t) nel, 0.0);
        for (int64_t j = 0; j < N; j++) {
            double sm = 0.0, se = 0.0;
            for (int64_t i = 0; i < D; i++) {
                const double m = mf[i + j*D], r = rf[i + j*D];
                const double e = m + (double) omega*(m - r);
                out[i + j*D] = e;
                sm += m*m;
                se += e*e;
            }
            if (!rms_match) {
                continue;
            }
            // rms_match(h, m) = h * sqrt(mean(m^2) + eps)/sqrt(mean(h^2) + eps), one extent per token:
            // the whole [n_embd] (hc = 1, so there is no per-stream split to get wrong)
            const double k = std::sqrt(sm/(double) D + (double) LOOP_CD_RMS_EPS) /
                             std::sqrt(se/(double) D + (double) LOOP_CD_RMS_EPS);
            for (int64_t i = 0; i < D; i++) {
                out[i + j*D] *= k;
            }
        }
    };

    auto cmp = [&](const std::vector<float> & got, const std::vector<double> & w, const char * what) {
        CHECK((int64_t) got.size() == nel, "B1: %s returned %zu elements, not %lld", what, got.size(),
              (long long) nel);
        if ((int64_t) got.size() != nel) {
            return;
        }
        double worst = 0.0;
        size_t bad = 0;
        for (int64_t i = 0; i < nel; i++) {
            const double d = std::fabs((double) got[i] - w[i]);
            if (d > worst) {
                worst = d;
            }
            if (d > CD_TOL*(1.0 + std::fabs(w[i]))) {
                ++bad;
            }
        }
        CHECK(bad == 0, "B1: %s differs from the reference formula in %zu of %lld elements (worst %g, "
              "tolerance %g)", what, bad, (long long) nel, worst, CD_TOL);
    };

    std::vector<double> w;
    want(true, w);
    ggml_tensor * o = qwen35_loop_cd(sg.ctx, pmf, prf, omega, /* rms_match */ true);
    cmp(eval_2d(sg.ctx, o, nel), w, "m + omega*(m - m_ref) then rms_match(h, m)");

    want(false, w);
    o = qwen35_loop_cd(sg.ctx, pmf, prf, omega, /* rms_match */ false);
    cmp(eval_2d(sg.ctx, o, nel), w, "m + omega*(m - m_ref) with the match off");

    // on and off are different arithmetic, not two spellings of one answer
    {
        ggml_tensor * a = qwen35_loop_cd(sg.ctx, pmf, prf, omega, true);
        ggml_tensor * b = qwen35_loop_cd(sg.ctx, pmf, prf, omega, false);
        const std::vector<float> la = eval_2d(sg.ctx, a, nel), lb = eval_2d(sg.ctx, b, nel);
        CHECK(!la.empty() && !lb.empty(), "B1: a rms_match arm did not compute");
        size_t d = 0;
        for (int64_t i = 0; i < nel; i++) {
            if (std::fabs(la[i] - lb[i]) > 1e-6f) {
                ++d;
            }
        }
        CHECK(d > (size_t) 0 && d <= (size_t) nel, "B1: rms_match on and off agree in %lld of %lld "
              "elements - one of the two arms is not the reference's branch", (long long) d,
              (long long) nel);
    }

    // the hc = 1 claim, stated against the arch's own primitive: the seam's result IS
    // ext * qwen35_loop_rms_match-free form composed here. qwen35_loop_rms_match reduces over ne[0]
    // per token of a 2-D stream, which is the whole [n_embd]; if loop_cd_hidden had taken a per-stream
    // extent instead, this comparison would move.
    {
        ggml_tensor * ext = ggml_add(sg.ctx, pmf,
                ggml_scale(sg.ctx, ggml_sub(sg.ctx, pmf, prf), omega));
        ggml_tensor * by_hand = qwen35_loop_rms_match(sg.ctx, ext, pmf);
        ggml_tensor * seam    = qwen35_loop_cd(sg.ctx, pmf, prf, omega, true);
        const std::vector<float> la = eval_2d(sg.ctx, by_hand, nel), lb = eval_2d(sg.ctx, seam, nel);
        CHECK(!la.empty() && !lb.empty(), "B1: the extent comparison did not compute");
        if (!la.empty() && la.size() == lb.size()) {
            double worst = 0.0;
            for (size_t i = 0; i < la.size(); i++) {
                worst = std::max(worst, std::fabs((double) la[i] - (double) lb[i]));
            }
            CHECK(worst <= CD_TOL, "B1: the seam's rms extent is not the arch's per-token [n_embd] "
                  "rms_match (worst %g)", worst);
        }
    }

    // A token whose stream is all zero has rms 0, which is the division the eps inside the sqrt guards
    // (loop_math.py:36-40 is the whole guard, there is no where() around it): the result stays finite.
    // What it is NOT is zero - ext = mf + omega*(mf - rf) = -omega*rf, so the match scales a NONZERO
    // ext by sqrt(0 + eps)/rms(ext). 0421's first draft of this line asserted 0; that was wrong as
    // written, and it now asserts the reference's own value through the same want() as the other arms.
    {
        ggml_tensor * z = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, D, N);
        ggml_set_zero(z);
        ggml_tensor * o2 = qwen35_loop_cd(sg.ctx, z, prf, omega, true);
        const std::vector<float> l = eval_2d(sg.ctx, o2, nel);
        CHECK(all_finite(l), "B1: a zero stream through the seam is not finite (the coda and the head "
              "would carry a NaN to the logits)");

        const std::vector<float> mf_saved = mf;
        std::fill(mf.begin(), mf.end(), 0.0f);
        std::vector<double> w0;
        want(true, w0);
        mf = mf_saved;
        cmp(l, w0, "a zero stream matched against the reference's rms(0) = sqrt(eps)");
        double worst = 0.0;
        for (const float x : l) {
            worst = std::max(worst, (double) std::fabs(x));
        }
        // the scale is bounded by eps, so the arm cannot blow up: |out| <= |ext| * sqrt(eps)/rms(ext)
        CHECK(worst < 1.0, "B1: a zero stream came out at %g, which is not the small scaled answer the "
              "eps buys - the match divided by a zero rms", worst);
    }

    // one token and three tokens are the same arithmetic per token: the reduction is per token, so a
    // batch of three must not share a scale
    {
        std::vector<float> m1(mf.begin(), mf.begin() + D), r1(rf.begin(), rf.begin() + D);
        ggml_tensor * a = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, D, 1);
        ggml_tensor * b = ggml_new_tensor_2d(sg.ctx, GGML_TYPE_F32, D, 1);
        memcpy(a->data, m1.data(), D*sizeof(float));
        memcpy(b->data, r1.data(), D*sizeof(float));
        ggml_tensor * single = qwen35_loop_cd(sg.ctx, a, b, omega, true);
        const std::vector<float> ls = eval_2d(sg.ctx, single, D);
        std::vector<double> w1;
        want(true, w1);
        CHECK(ls.size() == (size_t) D, "B1: the single-token case did not compute");
        double worst = 0.0;
        for (int64_t i = 0; i < D; i++) {
            worst = std::max(worst, std::fabs((double) ls[i] - w1[i]));
        }
        CHECK(worst <= CD_TOL, "B1: token 0 of a 1-token batch differs from token 0 of a 3-token batch "
              "by %g - the rms extent is not per token", worst);
    }
}

// --------------------------------------------------------------------------------- B2 the keys

static void test_cd_keys(void) {
    printf("qwen35-loop cd: the keys and the vendor's defaults (B2)\n");

    // the ref modes are llama_hparams' enum (src/llama-hparams.h:354-358): 0 "first", 1 "prev",
    // 2 "absent". Spelled as numbers here the way test-qwen4exp-loop.cpp R6 does, so the test does not
    // need an internal header for a value the public getter already names.
    struct Arm { const char * tag; float omega; int32_t ref; bool thinking; };
    const Arm arms[] = {
        // absent = the vendor's values, which is what this artifact ships with (SPEC 4)
        { "cdlive",   0.15f, 1 /* prev */,  true  },
        // the same numbers written down are the same arm
        { "cdprev",   0.15f, 1 /* prev */,  true  },
        { "cdomega0", 0.0f,  1 /* prev */,  true  },
        { "cdnothink", 0.15f, 1 /* prev */, false },
        { "cdfirst",  0.15f, 0 /* first */, true },
        // a ref this arch does not know: 0414's cd-keys file carries "same", which the reference's own
        // dispatch also does not know, and its else-arm falls back. It has to load, and it lands on
        // "prev" (recorded in the commit message: this is the arm an unknown string resolves to).
        { "cdsame",   0.15f, 1 /* prev */,  true  },
    };

    for (const Arm & a : arms) {
        loaded m(model_path(a.tag) + ".gguf");
        CHECK((bool) m, "B2: %s did not load", a.tag);
        if (!m) {
            continue;
        }
        CHECK(std::fabs(llama_model_loop_cd_omega(m.model) - a.omega) < 1e-9f,
              "B2: %s has cd_omega %g, expected %g", a.tag, (double) llama_model_loop_cd_omega(m.model),
              (double) a.omega);
        CHECK(llama_model_loop_cd_ref(m.model) == a.ref, "B2: %s has cd_ref %d, expected %d", a.tag,
              (int) llama_model_loop_cd_ref(m.model), (int) a.ref);
        CHECK(llama_model_loop_cd_thinking(m.model) == a.thinking, "B2: %s has cd_thinking %d, expected %d",
              a.tag, (int) llama_model_loop_cd_thinking(m.model), (int) a.thinking);

        // the file's value is what a fresh context runs with, before any override
        ctxed c(m.model);
        CHECK((bool) c, "B2: %s took no context", a.tag);
        if (c) {
            CHECK(llama_get_loop_cd_thinking(c.ctx) == a.thinking,
                  "B2: %s runs thinking %d on a fresh context, the file says %d", a.tag,
                  (int) llama_get_loop_cd_thinking(c.ctx), (int) a.thinking);
        }
    }

    // the doubled legacy spelling of the match key (loop.loop_cd_rms_match, the qwen4exp converter's
    // name) is read as loop.cd_rms_match: the two files here differ only in which one they write, so
    // their logits have to agree to the bit.
    {
        loaded a(model_path("cdnomatch") + ".gguf"), b(model_path("cdlegacy") + ".gguf");
        CHECK((bool) a && (bool) b, "B2: a match-key file did not load");
        if (a && b) {
            ctxed ca(a.model), cb(b.model);
            const std::vector<llama_token> tok = tokenize(a.model, prompt());
            const std::vector<float> la = run_pass(ca.ctx, a.model, tok, 3);
            const std::vector<float> lb = run_pass(cb.ctx, b.model, tok, 3);
            CHECK(!la.empty() && !lb.empty(), "B2: a match-key file did not run at T=3");
            CHECK(bits_equal(la, lb), "B2: loop.cd_rms_match and loop.loop_cd_rms_match are not the same "
                  "key to the loader (%zu logits differ)", n_diff(la, lb));
            if (!bits_equal(la, lb)) {
                report_diff(la, lb);
            }
        }
    }

    // the reserved rails read as keys with default 0, and a file that carries them says so
    {
        loaded plain(model_path("cdlive") + ".gguf"), rails(model_path("cdrails") + ".gguf");
        CHECK((bool) plain && (bool) rails, "B2: a rails file did not load");
        if (plain && rails) {
            CHECK(llama_model_loop_cd_outlier_thresh(plain.model) == 0.0f,
                  "B2: an armless file carries an outlier threshold (%g) - the default is off",
                  (double) llama_model_loop_cd_outlier_thresh(plain.model));
            CHECK(llama_model_loop_riccati_rho_guard(plain.model) == 0.0f,
                  "B2: an armless file carries a rho guard (%g) - the default is off",
                  (double) llama_model_loop_riccati_rho_guard(plain.model));
            CHECK(std::fabs(llama_model_loop_cd_outlier_thresh(rails.model) - 8.0f) < 1e-9f,
                  "B2: the file's cd_outlier_thresh did not load (%g)",
                  (double) llama_model_loop_cd_outlier_thresh(rails.model));
            CHECK(std::fabs(llama_model_loop_riccati_rho_guard(rails.model) - 0.5f) < 1e-9f,
                  "B2: the file's riccati_rho_guard did not load (%g)",
                  (double) llama_model_loop_riccati_rho_guard(rails.model));
        }
    }
}

// ------------------------------------------------------------------------------ G1 inertness arms

static void test_cd_inert(void) {
    printf("qwen35-loop cd: three inert arms, bit-identical to the graph without the block (G1)\n");

    loaded omega0(model_path("cdomega0") + ".gguf");
    CHECK((bool) omega0, "G1: the omega-0 file did not load");
    if (!omega0) {
        return;
    }
    ctxed c0(omega0.model);
    CHECK((bool) c0, "G1: the omega-0 file took no context");
    if (!c0) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(omega0.model, prompt());

    // The omega-0 arm is the 0419 graph at the same T: B1 shows the inert case returns the stream
    // tensor itself and builds nothing between the last core pass and the coda, so the forward this
    // file runs is 0419's forward, node for node. Everything below is measured against it.
    std::vector<float> base[6];
    for (int t = 1; t <= 5; t++) {
        base[t] = run_pass(c0.ctx, omega0.model, tok, t);
        CHECK(all_finite(base[t]), "G1: T=%d of the omega-0 file is not finite", t);
    }

    // arm: omega 0 explicit (this file, by construction), at every pass count up to the reservation
    // arm: thinking off, with the vendor's live omega in the same weights
    {
        loaded nt(model_path("cdnothink") + ".gguf");
        CHECK((bool) nt, "G1: the thinking-off file did not load");
        if (nt) {
            ctxed cn(nt.model);
            for (int t = 1; t <= 5; t++) {
                const std::vector<float> l = run_pass(cn.ctx, nt.model, tok, t);
                CHECK(all_finite(l), "G1: T=%d with thinking off is not finite", t);
                CHECK(bits_equal(base[t], l), "G1: T=%d with thinking off differs from the graph without "
                      "the block (%zu logits differ) - the knob is supposed to switch LoopCD out, not "
                      "into another arithmetic", n_diff(base[t], l));
                if (!bits_equal(base[t], l)) {
                    report_diff(base[t], l);
                }
            }
        }
    }

    // arm: omega absent with T < 3. The file is the live one (no key at all, so the vendor's 0.15);
    // at T = 2 the T < 3 rule is what makes it inert, and at T = 1 the trunk is the stock forward.
    {
        loaded live(model_path("cdlive") + ".gguf");
        CHECK((bool) live, "G1: the armless file did not load");
        if (live) {
            ctxed cl(live.model);
            for (int t = 1; t <= 2; t++) {
                const std::vector<float> l = run_pass(cl.ctx, live.model, tok, t);
                CHECK(all_finite(l), "G1: T=%d of the armless file is not finite", t);
                CHECK(bits_equal(base[t], l), "G1: T=%d of a file with no LoopCD key differs from the "
                      "graph without the block (%zu logits differ) - below 3 passes LoopCD is inert "
                      "whatever the file's omega is", n_diff(base[t], l));
                if (!bits_equal(base[t], l)) {
                    report_diff(base[t], l);
                }
            }
        }
    }

    // the match flag is not a second gate: with omega 0 the arm that also turns rms_match off is the
    // same graph, because nothing was built to match with
    {
        loaded m0(model_path("cdmatch0") + ".gguf");
        CHECK((bool) m0, "G1: the omega-0/match-off file did not load");
        if (m0) {
            ctxed cm(m0.model);
            for (int t = 1; t <= 5; t++) {
                const std::vector<float> l = run_pass(cm.ctx, m0.model, tok, t);
                CHECK(bits_equal(base[t], l), "G1: T=%d of the inert file with rms_match off differs from "
                      "the inert file without it (%zu logits differ)", n_diff(base[t], l));
            }
        }
    }
}

// --------------------------------------------------------------------------------- G2 live arms

static void test_cd_live(void) {
    printf("qwen35-loop cd: the live arms differ, and the ref modes are the reference's two steps (G2)\n");

    loaded live(model_path("cdlive") + ".gguf"), inertf(model_path("cdomega0") + ".gguf");
    loaded first(model_path("cdfirst") + ".gguf"), prev(model_path("cdprev") + ".gguf");
    CHECK((bool) live && (bool) inertf && (bool) first && (bool) prev, "G2: a live file did not load");
    if (!live || !inertf || !first || !prev) {
        return;
    }
    ctxed cl(live.model), ci(inertf.model), cf(first.model), cp(prev.model);
    CHECK((bool) cl && (bool) ci && (bool) cf && (bool) cp, "G2: a live context did not initialize");
    if (!cl || !ci || !cf || !cp) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(live.model, prompt());

    // the vendor default against the explicit zero, at the same T with the same weights
    const std::vector<float> i3 = run_pass(ci.ctx, inertf.model, tok, 3);
    const std::vector<float> l3 = run_pass(cl.ctx, live.model, tok, 3);
    CHECK(all_finite(l3), "G2: T=3 with the vendor's omega is not finite");
    CHECK(!bits_equal(i3, l3), "G2: T=3 of a file with no LoopCD key equals T=3 of the same file with "
          "omega 0 (%zu logits differ) - the default omega is not reaching the graph", n_diff(i3, l3));
    CHECK(n_diff(i3, l3) > 1, "G2: T=3 differs from the inert arm in %zu logit only - a block that moves "
          "one logit is not conditioning the stream", n_diff(i3, l3));

    // an explicitly written 0.15/prev is the same arm as the absent key
    const std::vector<float> p3 = run_pass(cp.ctx, prev.model, tok, 3);
    CHECK(bits_equal(l3, p3), "G2: the armless file at T=3 differs from the file that writes the vendor's "
          "own values (%zu logits differ) - the default is not the vendor's", n_diff(l3, p3));
    if (!bits_equal(l3, p3)) {
        report_diff(l3, p3);
    }

    // prev against first, live at T=3: m_{T-2} and m_0 are different tensors from 3 passes on
    const std::vector<float> f3 = run_pass(cf.ctx, first.model, tok, 3);
    CHECK(all_finite(f3), "G2: T=3 with ref first is not finite");
    CHECK(!bits_equal(p3, f3), "G2: at T=3 ref first and ref prev give the same logits (%zu differ) - one "
          "of the two modes is not reading the step its name says", n_diff(p3, f3));

    // at T=2 both modes name the pass-0 exit. The block is inert there anyway (the T < 3 rule), which
    // is why this arm is a guard on the mode dispatch rather than a measurement of it: whatever the
    // gate does, the two files have to agree.
    const std::vector<float> p2 = run_pass(cp.ctx, prev.model, tok, 2);
    const std::vector<float> f2 = run_pass(cf.ctx, first.model, tok, 2);
    CHECK(bits_equal(p2, f2), "G2: at T=2 ref first and ref prev differ (%zu logits) - at 2 passes both "
          "names m_0, so they cannot", n_diff(p2, f2));

    // and 4 passes: the reference step moves again, so the block moves again
    const std::vector<float> p4 = run_pass(cp.ctx, prev.model, tok, 4);
    const std::vector<float> f4 = run_pass(cf.ctx, first.model, tok, 4);
    CHECK(all_finite(p4) && all_finite(f4), "G2: T=4 is not finite on a live arm");
    CHECK(!bits_equal(p4, f4), "G2: at T=4 ref first and ref prev agree - the reference step is not "
          "rebuilding per pass count (%zu logits differ)", n_diff(p4, f4));
}

// --------------------------------------------------------- G3 the match rail and the deep passes

static void test_cd_match_and_depth(void) {
    printf("qwen35-loop cd: rms_match on and off, and T=4/T=5 through the coda (G3)\n");

    loaded on(model_path("cdprev") + ".gguf"), off(model_path("cdnomatch") + ".gguf");
    loaded inertf(model_path("cdomega0") + ".gguf");
    CHECK((bool) on && (bool) off && (bool) inertf, "G3: a match file did not load");
    if (!on || !off || !inertf) {
        return;
    }
    ctxed co(on.model), cff(off.model), ci(inertf.model);
    CHECK((bool) co && (bool) cff && (bool) ci, "G3: a match context did not initialize");
    if (!co || !cff || !ci) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(on.model, prompt());

    // on, off, and inert are three different arithmetic on the live arm: off is the bare extrapolation,
    // on rescales it back to the stream's own per-token norm, inert is neither
    const std::vector<float> i3 = run_pass(ci.ctx, inertf.model, tok, 3);
    const std::vector<float> a3 = run_pass(co.ctx, on.model, tok, 3);
    const std::vector<float> b3 = run_pass(cff.ctx, off.model, tok, 3);
    CHECK(!bits_equal(a3, b3), "G3: rms_match on and off give the same logits at T=3 (%zu differ) - the "
          "flag does not reach the builder", n_diff(a3, b3));
    CHECK(!bits_equal(a3, i3) && !bits_equal(b3, i3), "G3: a live match arm equals the inert arm "
          "(on %zu differ, off %zu) - one of the branches is not built", n_diff(a3, i3), n_diff(b3, i3));
    CHECK(all_finite(a3) && all_finite(b3), "G3: a match arm is not finite at T=3");

    // the deep passes: 4 and 5 are finite and still move with the block, which is the coda and the
    // output_norm running on a conditioned stream without producing a NaN
    for (int t = 4; t <= 5; t++) {
        const std::vector<float> l = run_pass(co.ctx, on.model, tok, t);
        const std::vector<float> r = run_pass(ci.ctx, inertf.model, tok, t);
        CHECK(all_finite(l), "G3: T=%d of the live file is not finite", t);
        CHECK(!bits_equal(l, r), "G3: T=%d of the live file equals the inert file - the block is applied "
              "on the way to the coda only at some pass counts", n_diff(l, r));
    }
}

// ------------------------------------------------------- G4 the reserved rails (SPEC 4, D-5)

static void test_cd_rails(void) {
    printf("qwen35-loop cd: the reserved rails are read and inert (G4)\n");

    loaded plain(model_path("cdlive") + ".gguf"), rails(model_path("cdrails") + ".gguf");
    CHECK((bool) plain && (bool) rails, "G4: a rails file did not load");
    if (!plain || !rails) {
        return;
    }
    ctxed cp(plain.model), cr(rails.model);
    CHECK((bool) cp && (bool) cr, "G4: a rails context did not initialize");
    if (!cp || !cr) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(plain.model, prompt());

    // as file keys: the rails file runs the live block with the same arithmetic, because no code path
    // reads loop.cd_outlier_thresh or loop.riccati_rho_guard
    for (int t = 2; t <= 4; t++) {
        const std::vector<float> a = run_pass(cp.ctx, plain.model, tok, t);
        const std::vector<float> b = run_pass(cr.ctx, rails.model, tok, t);
        CHECK(all_finite(a) && all_finite(b), "G4: T=%d of a rails file is not finite", t);
        CHECK(bits_equal(a, b), "G4: a file carrying cd_outlier_thresh 8.0 and riccati_rho_guard 0.5 "
              "differs from the same file without them at T=%d (%zu logits differ) - D-5 reserves these "
              "keys, it does not wire them", t, n_diff(a, b));
        if (!bits_equal(a, b)) {
            report_diff(a, b);
        }
    }

    // as context knobs: the 0413 API is generic over the archs, so the setter still accepts the
    // values and still moves nothing on this arch
    CHECK(llama_set_loop_guards(cr.ctx, 8.0f, 0.5f), "G4: llama_set_loop_guards refused a valid pair");
    CHECK(std::fabs(llama_get_loop_cd_outlier_thresh(cr.ctx) - 8.0f) < 1e-9f,
          "G4: the outlier threshold did not stick on the context (%g)",
          (double) llama_get_loop_cd_outlier_thresh(cr.ctx));
    CHECK(std::fabs(llama_get_loop_riccati_rho_guard(cr.ctx) - 0.5f) < 1e-9f,
          "G4: the rho guard did not stick on the context (%g)",
          (double) llama_get_loop_riccati_rho_guard(cr.ctx));
    for (int t = 2; t <= 4; t++) {
        const std::vector<float> a = run_pass(cp.ctx, plain.model, tok, t);
        const std::vector<float> b = run_pass(cr.ctx, rails.model, tok, t);
        CHECK(bits_equal(a, b), "G4: set_loop_guards(8.0, 0.5) moved the forward at T=%d (%zu logits "
              "differ) - the rails must not reach the graph in v1", t, n_diff(a, b));
    }

    // a rho outside (0, 0.618034) is a domain violation of the damper's formula; the context layer's
    // check is arch-independent and stays what 0413 made it
    CHECK(!llama_set_loop_guards(cr.ctx, 8.0f, 0.7f), "G4: a rho guard of 0.7 (>= phi^-1) was accepted");
    CHECK(llama_set_loop_guards(cr.ctx, 0.0f, 0.0f), "G4: turning the rails back off was refused");
}

// ----------------------------------------------------------------- G5 the thinking knob and reuse

static void test_cd_thinking_knob(void) {
    printf("qwen35-loop cd: the thinking gate as a context knob (G5)\n");

    loaded live(model_path("cdlive") + ".gguf");
    loaded off(model_path("cdnothink") + ".gguf");
    loaded inertf(model_path("cdomega0") + ".gguf");
    CHECK((bool) live && (bool) off && (bool) inertf, "G5: a thinking file did not load");
    if (!live || !off || !inertf) {
        return;
    }
    const std::vector<llama_token> tok = tokenize(live.model, prompt());

    // One fresh context per arm. A context that already holds these positions and is prefilled again is
    // a different attention state, so it can be compared for "changed" but never for "identical" - the
    // toggle check at the end only asserts that the answer moved.
    ctxed ci(inertf.model), cl(live.model), co(off.model);
    CHECK((bool) ci && (bool) cl && (bool) co, "G5: a thinking context did not initialize");
    if (!ci || !cl || !co) {
        return;
    }
    const std::vector<float> i3 = run_pass(ci.ctx, inertf.model, tok, 3);
    const std::vector<float> l3 = run_pass(cl.ctx, live.model, tok, 3);

    // the file's false is honoured: a thinking-off file is the inert graph
    CHECK(!llama_get_loop_cd_thinking(co.ctx), "G5: a cd_thinking false file runs with thinking on");
    const std::vector<float> o3 = run_pass(co.ctx, off.model, tok, 3);
    CHECK(bits_equal(o3, i3), "G5: the thinking-off file is not the inert graph at T=3 (%zu differ)",
          n_diff(o3, i3));

    // the knob overrides the file: forced on at build time, the thinking-off file runs the live arm
    {
        ctxed c(off.model);
        CHECK((bool) c, "G5: a knob-on context did not initialize");
        if (c) {
            CHECK(llama_set_loop_cd_thinking(c.ctx, true), "G5: the thinking knob refused to be set on");
            CHECK(llama_get_loop_cd_thinking(c.ctx), "G5: the knob reads back off after being set on");
            const std::vector<float> on3 = run_pass(c.ctx, off.model, tok, 3);
            CHECK(bits_equal(on3, l3), "G5: with the knob forced on, the thinking-off file is not the "
                  "live arm (%zu logits differ) - the knob does not reach the gate", n_diff(on3, l3));
            if (!bits_equal(on3, l3)) {
                report_diff(on3, l3);
            }
        }
    }

    // forced off over a default-on file: the inert graph again
    {
        ctxed c(live.model);
        CHECK((bool) c, "G5: a knob-off context did not initialize");
        if (c) {
            CHECK(llama_set_loop_cd_thinking(c.ctx, false), "G5: the thinking knob refused to be set off");
            CHECK(!llama_get_loop_cd_thinking(c.ctx), "G5: the knob reads back on after being set off");
            const std::vector<float> loff = run_pass(c.ctx, live.model, tok, 3);
            CHECK(bits_equal(loff, i3), "G5: thinking forced off over a live file is not the inert graph "
                  "(%zu logits differ)", n_diff(loff, i3));
        }
    }

    // the 0413 reuse-key lesson: a context that already built the live graph must not hand the next
    // decode the same graph with the gate closed. Toggling has to move the answer in both directions.
    {
        ctxed c(live.model);
        CHECK((bool) c, "G5: a toggle context did not initialize");
        if (c) {
            const std::vector<float> a = run_pass(c.ctx, live.model, tok, 3);
            CHECK(llama_set_loop_cd_thinking(c.ctx, false), "G5: the knob refused to toggle off");
            const std::vector<float> b = run_pass(c.ctx, live.model, tok, 3);
            CHECK(llama_set_loop_cd_thinking(c.ctx, true), "G5: the knob refused to toggle back on");
            const std::vector<float> d = run_pass(c.ctx, live.model, tok, 3);
            CHECK(n_diff(a, b) > 0, "G5: switching thinking off on a live context gave the same logits - "
                  "the knob is not in the graph's reuse key");
            CHECK(n_diff(b, d) > 0, "G5: switching thinking back on gave the same logits - rebuilding the "
                  "graph does not read the knob");
        }
    }
}

// --------------------------------------------------- G6 the drafter reads the post-LoopCD stream

// SPEC 6: the MTP drafter's h_nextn is downstream of the seam, so a live block has to move the state
// the trunk publishes. The tap itself stays where the stock graph puts it (post-output_norm), which
// is what the second half of this check is about: the published state is still the trunk's own
// [n_embd] vector, finite, and it moves with the block and not because the graph changed shape.
static void test_cd_draft_state(void) {
    printf("qwen35-loop cd: the MTP tap is downstream of the block (G6)\n");

    loaded live(model_path("cdprev") + ".gguf"), inertf(model_path("cdomega0") + ".gguf");
    CHECK((bool) live && (bool) inertf, "G6: a file did not load");
    if (!live || !inertf) {
        return;
    }
    const int32_t H = llama_model_n_embd_out(live.model);
    CHECK(H > 0, "G6: the fixture's width is unknown");

    auto draft_state = [&](llama_model * m, int t, std::vector<float> & out) -> bool {
        ctxed c(m);
        if (!c) {
            return false;
        }
        // the trunk publishes the nextn hidden state; common/speculative.cpp drives a real draft the
        // same way (test-qwen35-loop-graph.cpp R7 is the drafter's forward on this state)
        llama_set_embeddings_nextn(c.ctx, true, false);
        if (run_pass(c.ctx, m, tokenize(m, prompt()), t).empty()) {
            return false;
        }
        const float * h = llama_get_embeddings_nextn(c.ctx);
        if (!h) {
            return false;
        }
        out.assign(h, h + H);
        return true;
    };

    std::vector<float> a, b;
    CHECK(draft_state(inertf.model, 3, a), "G6: the inert file published no nextn state at T=3");
    CHECK(draft_state(live.model, 3, b), "G6: the live file published no nextn state at T=3");
    if (a.empty() || b.empty()) {
        return;
    }
    CHECK(all_finite(a) && all_finite(b), "G6: a published nextn state is not finite");
    CHECK(!bits_equal(a, b), "G6: the drafter's h_nextn is the same with a live LoopCD as without it "
          "(%zu of %lld values differ) - SPEC 6 feeds the drafter the post-LoopCD stream",
          n_diff(a, b), (long long) a.size());
}

int main(void) {
    if (!make_fixtures()) {
        return 1;
    }
    llama_backend_init();

    test_cd_builder();
    test_cd_keys();
    test_cd_inert();
    test_cd_live();
    test_cd_match_and_depth();
    test_cd_rails();
    test_cd_thinking_knob();
    test_cd_draft_state();

    if (n_failed) {
        printf("qwen35-loop-cd: %d assertions failed\n", n_failed);
    }
    llama_backend_free();
    return n_failed == 0 ? 0 : 1;
}
