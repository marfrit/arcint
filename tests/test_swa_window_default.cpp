// 1.8.5 (test, red first): --llama-swa-window becomes the code default for Inkling 2 Mini ONLY.
//
// Today the option is one bool, opt-in: a start that names neither flag gets the library's
// full-size sliding-window KV cache for every model. The item makes the option three-state -
// -1 neither flag (the model's own default decides), 1 --llama-swa-window, 0
// --no-llama-swa-window - and resolves the unset case per model: on for Inkling 2 Mini, off for
// every other architecture, so no other served model's cache size, prefix reuse or checkpoint
// memory moves.
//
// What this cell reaches: the parsed state (Config::llama_swa_window_state, src/config.h) and the
// three pure rules of src/core/swa_window.h that the load line resolves through -
// swa_window_model_default (the per-model default), swa_window_effective (state plus architecture,
// what the start gets) and swa_window_dory_refused (the last_loop refusal stands only for an
// explicitly set flag). Their bodies in the tree are the stub of today's rule - off for every
// model, and the Dory rule today can only be reached by a set flag - so every row that names a flag
// is green and the rows that name Inkling's default are red until the bodies and the call sites in
// src/exec/backend_llama.cpp (the swa_window_ read, cp.swa_full, the Dory refusal) change.
//
// The site itself - which line prints, which cache type the context gets, that the Dory refusal
// reads the state - is text: tests/python/test_swa_window_default_sites.py. No device, no model.
#include "config.h"
#include "core/swa_window.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace lgc;

namespace {

int g_checks = 0;
int g_failed = 0;
int g_group_checks = 0;
int g_group_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; ++g_group_checks; if (!(cond)) { ++g_failed; ++g_group_failed; \
        std::printf("FAIL: swa "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

void group(const char * what) {
    std::printf("swa-window %s: %d checks, %d failed\n", what, g_group_checks, g_group_failed);
    g_group_checks = 0;
    g_group_failed = 0;
}

// the parse, as tests/test_config.cpp drives it
ArgParse run(std::vector<const char *> args, Config & cfg) {
    std::vector<char *> argv;
    argv.push_back(const_cast<char *>("arcint"));
    for (const char * a : args) argv.push_back(const_cast<char *>(a));
    return parse_args(static_cast<int>(argv.size()), argv.data(), cfg);
}

// ---- 1. the option's three states ----
// Unset is the new case: the state stays -1 and the model decides. The two flag texts keep today's
// meaning (on / off) and must reach it as a state, not as the bool.
void check_parse() {
    {
        Config cfg;
        const bool ok = run({"--gguf", "/m/q.gguf"}, cfg).ok;
        CHECK(ok && cfg.llama_swa_window_state == -1,
              "neither flag: state -1 (the model's default decides), parsed %d state %d", (int) ok,
              cfg.llama_swa_window_state);
    }
    {
        Config cfg;
        const bool ok = run({"--gguf", "/m/q.gguf", "--llama-swa-window"}, cfg).ok;
        CHECK(ok && cfg.llama_swa_window_state == 1,
              "--llama-swa-window: state 1, parsed %d state %d", (int) ok, cfg.llama_swa_window_state);
    }
    {
        Config cfg;
        const bool ok = run({"--gguf", "/m/q.gguf", "--no-llama-swa-window"}, cfg).ok;
        CHECK(ok && cfg.llama_swa_window_state == 0,
              "--no-llama-swa-window: state 0 (off, whatever the model), parsed %d state %d", (int) ok,
              cfg.llama_swa_window_state);
    }
    group("parse");
}

// ---- 2. the per-model default: Inkling 2 Mini on, every other architecture off ----
// The architectures are the ones this binary loads (src/core/admission.cpp, plus the plain Inkling
// one), and two it does not, so the rule is "Inkling on, everything else off", not a deny list.
void check_model_default() {
    const char * const on[] = { "inkling2", "inkling2_loop" };
    for (const char * const a : on)
        CHECK(swa_window_model_default(a), "the model default is ON for %s (the unit runs the window-sized cache)", a);
    const char * const off[] = { "llama", "gemma4", "granite", "dory", "qwen35", "qwen35moe", "qwen4exp",
                                 "qwen2vl", "qwen3tts", "llama4", "" };
    for (const char * const a : off)
        CHECK(!swa_window_model_default(a), "the model default is OFF for %s (its cache, prefix reuse and "
                                            "checkpoint memory stay as they are)", a[0] ? a : "(empty)");
    group("model default");
}

// ---- 3. what a start gets: the flag when it set it, the model's default when neither did ----
void check_effective() {
    struct row { int state; const char * arch; bool want; };
    const row t[] = {
        { -1, "inkling2",      true  },   // the new case: an Inkling start runs the window-sized cache
        { -1, "inkling2_loop", true  },
        { -1, "qwen35moe",     false },   // every other model keeps the library's full-size cache
        { -1, "llama",         false },
        {  1, "inkling2_loop", true  },   // a flag says what it says today, whatever the model
        {  1, "qwen35moe",     true  },
        {  0, "inkling2",      false },   // --no- turns the model's default off
        {  0, "qwen35moe",     false },
    };
    for (const row & e : t) {
        const bool got = swa_window_effective(e.state, e.arch);
        CHECK(got == e.want, "state %d arch %s: effective %d, want %d", e.state, e.arch, (int) got, (int) e.want);
    }
    group("effective");
}

// ---- 4. the Dory interaction: an explicitly set flag only ----
// backend_llama.cpp refuses --llama-swa-window with a last_loop Dory KV (that mode's prefill is
// chunk-boundary dependent, so a checkpoint resume cannot be held to the same logits). The refusal
// may follow the flag, never the new default: an unset start must not refuse a Dory model. Today's
// rule for the two states the bool reached, so these rows are green at the stub and only a
// mutation - letting the state decide - turns them red.
void check_dory() {
    struct row { int state; bool last_loop; bool want; };
    const row t[] = {
        { -1, true,  false },   // Dory's own default stays off: the default never refuses
        { -1, false, false },
        {  0, true,  false },
        {  0, false, false },
        {  1, true,  true  },   // the flag, explicitly set, with last_loop: refused, per_loop serves
        {  1, false, false },
    };
    for (const row & e : t) {
        const bool got = swa_window_dory_refused(e.state, e.last_loop);
        CHECK(got == e.want, "state %d last_loop %d: refused %d, want %d", e.state, (int) e.last_loop, (int) got,
              (int) e.want);
    }
    group("dory last_loop");
}

}  // namespace

int main() {
    check_parse();
    check_model_default();
    check_effective();
    check_dory();
    std::printf("swa-window default: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0 ? 1 : 0;
}
