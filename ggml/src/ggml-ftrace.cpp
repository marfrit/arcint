// 0277: the Fusionator trace (fusionator-trace v1): the knob, the producer's phase, the record writer.
//
// Off by default: nothing here reads the environment twice, opens a file, or holds a node back unless
// GGML_OPENCL_FUSIONATOR_TRACE names a file. The writer is the producer's half of the adapter: a backend (or a
// structure-only tool) brackets a graph, this file turns one graph call into one line a node, in the order the
// graph runs them, and the header once, at the first graph it records.
//
// The rules are the tests': ggml/include/ggml-ftrace.h is the contract, tests/test-ggml-ftrace.cpp the knob,
// the phase and the ubatch, tests/python/test_ftrace_writer_run.py the file itself. A phase's step is its index
// among the graphs the producer ran; a graph of the same ubatch as the graph before it is a split of its step,
// not a step of its own.
//
// Red arms (GGML_FTRACE_RED, named test hooks, never defined by a product build): 1, 2, 3, 4, 5, 6, 7, 8, 9;
// 0285's fusion catalogue: 15, 16, 17.
#include "ggml-ftrace.h"
#include "ggml-impl.h"
#include "ggml-backend.h"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <cstdlib>

// The four knob texts, read here and nowhere else: a backend asks for the config, never for a name.
#define GGML_FTRACE_KNOB_TRACE "GGML_OPENCL_FUSIONATOR_TRACE"
#define GGML_FTRACE_KNOB_STEPS "GGML_OPENCL_FUSIONATOR_STEPS"
#define GGML_FTRACE_KNOB_SKIP  "GGML_OPENCL_FUSIONATOR_SKIP"
#define GGML_FTRACE_KNOB_FLAGS "GGML_OPENCL_FUSIONATOR_FLAGS"

#define GGML_FTRACE_ADAPTER "ggml-ftrace 1"

static std::mutex g_ft_mtx;

// ---------------------------------------------------------------------------------------------
// the knob

static bool ft_count(const char * text, int lo, int hi, int * out) {
    if (!text || text[0] == '\0') {
        return false;  // an unset text is not bad, the caller does not ask; an empty one is
    }

    long long v = 0;

    for (const char * p = text; *p; p++) {
        if (*p < '0' || *p > '9') {
            return false;  // a sign, a space, a letter: not a count
        }
        v = v * 10 + (*p - '0');
        if (v > (long long) hi) {
            return false;
        }
    }

    if (v < (long long) lo) {
        return false;
    }

    *out = (int) v;

    return true;
}

struct ggml_ftrace_config ggml_ftrace_config_parse(const char * trace, const char * steps, const char * skip, const char * flags) {
    struct ggml_ftrace_config cfg;

    cfg.enabled     = trace != NULL && trace[0] != '\0';
    cfg.path        = cfg.enabled ? trace : NULL;
    cfg.steps       = 2;
    cfg.skip        = 0;
    cfg.flags       = flags;          // the caller's text, never a copy; NULL is unset, "" is a text
    cfg.empty_trace = trace != NULL && trace[0] == '\0';
    cfg.bad_steps   = false;
    cfg.bad_skip    = false;

#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 1
    // arm 1: an unset trace text counts as enabled, with a default path
    if (!trace) {
        cfg.enabled = true;
        cfg.path    = "ggml-ftrace.jsonl";
    }
#endif

    if (steps) {
        int v = 2;
        if (ft_count(steps, 1, 1000000, &v)) {
            cfg.steps = v;
        } else {
            cfg.bad_steps = true;
        }
    }

    if (skip) {
        int v = 0;
        if (ft_count(skip, 0, 1000000, &v)) {
            cfg.skip = v;
        } else {
            cfg.bad_skip = true;
        }
    }

    return cfg;
}

// the knob's lines, once: inside the static's initialisation, so a second call to config_env cannot repeat them
static void ft_config_log(const struct ggml_ftrace_config * cfg) {
    if (cfg->empty_trace) {
        GGML_LOG_WARN("ggml_ftrace: %s is empty: no trace is written\n", GGML_FTRACE_KNOB_TRACE);
        return;
    }

    if (!cfg->enabled) {
        return;
    }

    if (cfg->bad_steps) {
        GGML_LOG_WARN("ggml_ftrace: %s=%s is not a count 1..1000000: 2 is used\n",
                      GGML_FTRACE_KNOB_STEPS, getenv(GGML_FTRACE_KNOB_STEPS));
    }

    if (cfg->bad_skip) {
        GGML_LOG_WARN("ggml_ftrace: %s=%s is not a count 0..1000000: 0 is used\n",
                      GGML_FTRACE_KNOB_SKIP, getenv(GGML_FTRACE_KNOB_SKIP));
    }

    GGML_LOG_INFO("ggml_ftrace: tracing to %s: %d graphs a phase after %d skipped; timings under this knob are not speed figures\n",
                  cfg->path, cfg->steps, cfg->skip);
}

const struct ggml_ftrace_config * ggml_ftrace_config_env(void) {
    struct ft_env {
        struct ggml_ftrace_config cfg;

        ft_env() {
            cfg = ggml_ftrace_config_parse(getenv(GGML_FTRACE_KNOB_TRACE),
                                           getenv(GGML_FTRACE_KNOB_STEPS),
                                           getenv(GGML_FTRACE_KNOB_SKIP),
                                           getenv(GGML_FTRACE_KNOB_FLAGS));
            ft_config_log(&cfg);
        }
    };

    static const ft_env once;

    return &once.cfg;
}

// ---------------------------------------------------------------------------------------------
// the phase and the ubatch: process-wide atomics

static std::atomic<int>       g_ft_phase{ (int) GGML_FTRACE_PHASE_AUTO };
static std::atomic<uint64_t>  g_ft_ubatch_gen{ 0 };
static std::atomic<int64_t>   g_ft_ubatch_rows{ 0 };
static std::atomic<int64_t>   g_ft_ubatch_pos0{ -1 };

const char * ggml_ftrace_phase_name(enum ggml_ftrace_phase phase, int64_t n_rows) {
    if (phase == GGML_FTRACE_PHASE_AUTO) {
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 5
        // arm 5: AUTO with one row is called prefill
        if (n_rows >= 1) {
            return "prefill";
        }
#endif
        return n_rows > 1 ? "prefill" : (n_rows == 1 ? "decode" : "other");
    }

    switch (phase) {
        case GGML_FTRACE_PHASE_PREFILL:       return "prefill";
        case GGML_FTRACE_PHASE_DECODE:        return "decode";
        case GGML_FTRACE_PHASE_MTP:           return "mtp";
        case GGML_FTRACE_PHASE_DSPARK_VERIFY: return "dspark-verify";
        case GGML_FTRACE_PHASE_OTHER:         return "other";
        default:                              return "other";
    }
}

void ggml_ftrace_set_phase(enum ggml_ftrace_phase phase) {
    const int v = ((int) phase < (int) GGML_FTRACE_PHASE_AUTO || (int) phase >= (int) GGML_FTRACE_PHASE_COUNT)
                      ? (int) GGML_FTRACE_PHASE_OTHER
                      : (int) phase;

    g_ft_phase.store(v);
}

enum ggml_ftrace_phase ggml_ftrace_get_phase(void) {
    return (enum ggml_ftrace_phase) g_ft_phase.load();
}

void ggml_ftrace_begin_ubatch(int64_t n_rows, int64_t pos0) {
    g_ft_ubatch_rows.store(n_rows);
    g_ft_ubatch_pos0.store(pos0);
    g_ft_ubatch_gen.fetch_add(1);
}

uint64_t ggml_ftrace_get_ubatch(int64_t * n_rows, int64_t * pos0) {
    const uint64_t gen = g_ft_ubatch_gen.load();

    if (n_rows) {
        *n_rows = g_ft_ubatch_rows.load();
    }
    if (pos0) {
        *pos0 = g_ft_ubatch_pos0.load();
    }

    return gen;
}

// ---------------------------------------------------------------------------------------------
// the header's facts

static std::vector<std::pair<std::string, std::string>> g_ft_run;  // (key, JSON text), in the order first set
static bool         g_ft_dev_set   = false;
static std::string  g_ft_backend;
static std::string  g_ft_dev_name;
static std::string  g_ft_dev_driver;
static double       g_ft_dev_bw    = 1.0;
static double       g_ft_dev_lc    = 0.0;
static std::string  g_ft_dev_bw_m;
static std::string  g_ft_dev_lc_m;

static void ft_run_set(const char * key, const std::string & value) {
    for (size_t i = 0; i < g_ft_run.size(); i++) {
        if (g_ft_run[i].first == key) {
            return;  // the first value set for a key stays
        }
    }

    g_ft_run.emplace_back(key, value);
}

void ggml_ftrace_set_run_str(const char * key, const char * value) {
    if (!key) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_ft_mtx);

    ft_run_set(key, value ? std::string(value) : std::string());
}

void ggml_ftrace_set_run_int(const char * key, int64_t value) {
    if (!key) {
        return;
    }

    char buf[32];

    std::snprintf(buf, sizeof(buf), "%lld", (long long) value);

    std::lock_guard<std::mutex> lock(g_ft_mtx);

    ft_run_set(key, buf);
}

void ggml_ftrace_set_device(const char * backend, const struct ggml_ftrace_device * dev) {
    std::lock_guard<std::mutex> lock(g_ft_mtx);

    g_ft_backend = backend ? std::string(backend) : std::string("none");

    if (!dev) {
        return;
    }

    g_ft_dev_set    = true;
    g_ft_dev_name   = dev->name               ? std::string(dev->name)               : std::string("unknown");
    g_ft_dev_driver = dev->driver             ? std::string(dev->driver)             : std::string();
    g_ft_dev_bw     = std::isfinite(dev->bandwidth_gbs) ? dev->bandwidth_gbs : 1.0;
    g_ft_dev_lc     = std::isfinite(dev->launch_cost_us) ? dev->launch_cost_us : 0.0;
    g_ft_dev_bw_m   = dev->bandwidth_method   ? std::string(dev->bandwidth_method)   : std::string("not measured");
    g_ft_dev_lc_m   = dev->launch_cost_method ? std::string(dev->launch_cost_method) : std::string("not measured");
}

// 0285: the backend's declared fusions (fusion_catalogue, fusionator-trace 1.1), kept in call order until the
// header is written; a call the header could not carry is refused with one WARN and changes nothing
struct ft_fusion {
    std::string name;
    std::string chains;      // JSON text, written verbatim
    int         state;
    std::string reason;      // "": not written
    std::string sw;          // "": not written
};

static std::vector<ft_fusion> g_ft_fusions;
static bool                   g_ft_header_written = false;

void ggml_ftrace_add_fusion(const struct ggml_ftrace_fusion * f) {
    if (!ggml_ftrace_config_env()->enabled) {
        return;
    }

    if (f == nullptr || f->name == nullptr || f->name[0] == '\0') {
        GGML_LOG_WARN("ggml_ftrace: a fusion without a name is not declared\n");
        return;
    }

    std::lock_guard<std::mutex> lock(g_ft_mtx);

#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 17
    const bool late = false;   // arm 17: a declaration after the header is kept (and never written)
#else
    const bool late = g_ft_header_written;
#endif
    if (late) {
        GGML_LOG_WARN("ggml_ftrace: fusion \"%s\" not declared: the header is already written\n", f->name);
        return;
    }

    for (const ft_fusion & e : g_ft_fusions) {
        if (e.name == f->name) {
            GGML_LOG_WARN("ggml_ftrace: fusion \"%s\" not declared: the name is already declared\n", f->name);
            return;
        }
    }

    if (f->chains_json == nullptr || f->chains_json[0] == '\0') {
        GGML_LOG_WARN("ggml_ftrace: fusion \"%s\" not declared: no chains\n", f->name);
        return;
    }

    const int state = (int) f->state;

    if (state < (int) GGML_FTRACE_FUSION_ON || state > (int) GGML_FTRACE_FUSION_DOWNGRADED) {
        GGML_LOG_WARN("ggml_ftrace: fusion \"%s\" not declared: unknown state\n", f->name);
        return;
    }

    if (state == (int) GGML_FTRACE_FUSION_DOWNGRADED && (f->reason == nullptr || f->reason[0] == '\0')) {
        GGML_LOG_WARN("ggml_ftrace: fusion \"%s\" not declared: a downgraded fusion needs a reason\n", f->name);
        return;
    }

    ft_fusion e;
    e.name   = f->name;
    e.chains = f->chains_json;
    e.state  = state;
    e.reason = f->reason != nullptr ? f->reason : "";
    e.sw     = f->switch_text != nullptr ? f->switch_text : "";
    g_ft_fusions.push_back(e);
}

// ---------------------------------------------------------------------------------------------
// the writer

static FILE * g_ft_file        = nullptr;  // the trace, opened at the first recorded graph
static bool   g_ft_open_failed = false;
static bool   g_ft_stopped     = false;

static uint64_t          g_ft_prev_gen  = 0;
static std::string       g_ft_prev_name;
static bool              g_ft_have_call = false;
static int               g_ft_counter[GGML_FTRACE_PHASE_COUNT] = { 0, 0, 0, 0, 0, 0 };
static int               g_ft_step      = 0;
static int               g_ft_split     = 0;
static size_t            g_ft_id_base   = 0;
static std::string       g_ft_name;              // this call's phase text
static int               g_ft_bucket    = (int) GGML_FTRACE_PHASE_OTHER;
static bool              g_ft_writes    = false;  // this call writes records
static bool              g_ft_step_rec  = false;  // its current step is inside the window
static std::unordered_map<const void *, std::string> g_ft_ids;
static int64_t           g_ft_depth     = 0;
static bool              g_ft_depth_set = false;

static void ft_json_str(FILE * f, const char * s) {
    fputc('"', f);

    for (const unsigned char * p = (const unsigned char *) s; *p; p++) {
        switch (*p) {
            case '"':  std::fputs("\\\"", f); break;
            case '\\': std::fputs("\\\\", f); break;
            case '\n': std::fputs("\\n",  f); break;
            case '\r': std::fputs("\\r",  f); break;
            case '\t': std::fputs("\\t",  f); break;
            default:
                if (*p < 0x20) {
                    std::fprintf(f, "\\u%04x", (unsigned) *p);
                } else {
                    fputc(*p, f);
                }
        }
    }

    fputc('"', f);
}

static void ft_json_str(const std::string & s) {
    ft_json_str(g_ft_file, s.c_str());
}

static bool ft_is_view(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

template <typename T>
static void ft_json_shape(const T * v, bool outermost_first) {
    std::fputc('[', g_ft_file);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        std::fprintf(g_ft_file, i ? ",%lld" : "%lld", (long long) v[outermost_first ? GGML_MAX_DIMS - 1 - i : i]);
    }
    std::fputc(']', g_ft_file);
}

static std::string ft_id_of(const struct ggml_tensor * t) {
    const auto it = g_ft_ids.find(t);

    return it == g_ft_ids.end() ? std::string() : it->second;
}

static void ft_leaf(const struct ggml_tensor * t) {
    std::fputs("{\"leaf\":", g_ft_file);

    const char * name = ggml_get_name(t);

    ft_json_str(name && name[0] ? name : "unnamed");

    if (t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        std::fputs(",\"kind\":\"weight\"", g_ft_file);
    } else if (t->flags & GGML_TENSOR_FLAG_INPUT) {
        std::fputs(",\"kind\":\"input\"", g_ft_file);
    }

    std::fputs(",\"dtype\":", g_ft_file);
    ft_json_str(ggml_type_name(t->type));
    std::fputs(",\"ne\":", g_ft_file);
    ft_json_shape(t->ne, false);
    std::fputs(",\"nb\":", g_ft_file);
    ft_json_shape(t->nb, false);
    fputc('}', g_ft_file);
}

static void ft_input(const struct ggml_tensor * t) {
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 4
    // arm 4: the pointer map is not consulted: every source is a leaf
    ft_leaf(t);
    return;
#else
    const std::string id = ft_id_of(t);

    if (!id.empty()) {
        ft_json_str(id);
    } else {
        ft_leaf(t);
    }
#endif
}

// a tensor named by reference: its id in this graph, else its name as a leaf, else null
static void ft_ref(const struct ggml_tensor * t) {
    if (!t) {
        std::fputs("null", g_ft_file);
        return;
    }

    const std::string id = ft_id_of(t);

    if (!id.empty()) {
        ft_json_str(id);
        return;
    }

    const char * name = ggml_get_name(t);

    if (name && name[0]) {
        ft_json_str(name);
    } else {
        std::fputs("null", g_ft_file);
    }
}

static void ft_fused(const struct ggml_ftrace_node * n) {
    std::fputs("{\"group\":\"g", g_ft_file);
    std::fprintf(g_ft_file, "%d", (int) g_ft_id_base + std::atoi(n->fused_group));
    std::fputs("\",\"name\":", g_ft_file);
    ft_json_str(n->fused_name ? n->fused_name : "unnamed");
    std::fprintf(g_ft_file, ",\"lead\":%s}", n->fused_lead ? "true" : "false");
}

static void ft_header(const struct ggml_ftrace_config * cfg) {
    // 0285: a header that carries a fusion catalogue says 1.1; without one it is the 1.0 header, byte for byte
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 15
    const char * schema_version = "1.0";   // arm 15: the catalogue under a 1.0 header
#else
    const char * schema_version = g_ft_fusions.empty() ? "1.0" : "1.1";
#endif

    std::fprintf(g_ft_file, "{\"record\":\"header\",\"schema\":\"fusionator-trace\",\"version\":\"%s\",\"producer\":{\"name\":\"ggml\",\"version\":", schema_version);

    char version[128];

    std::snprintf(version, sizeof(version), "%s %s", ggml_version(), ggml_commit());
    ft_json_str(version);

    const char * backend = g_ft_backend.empty() ? "none" : g_ft_backend.c_str();

    std::fputs(",\"backend\":", g_ft_file);
    ft_json_str(backend);
    std::fputs(",\"adapter\":", g_ft_file);

    std::string adapter = std::string(GGML_FTRACE_ADAPTER) + " (" + (g_ft_backend.empty() ? "structure-only" : g_ft_backend) + ")";
    ft_json_str(adapter);

    std::fputs("},\"device\":{", g_ft_file);

    if (!g_ft_dev_set) {
        std::fputs("\"name\":\"none (structure-only)\",\"bandwidth_gbs\":{\"value\":1,\"method\":\"not measured: a structure-only trace has no device; placeholder 1\"},\"launch_cost_us\":{\"value\":0", g_ft_file);
#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 6)
        std::fputs(",\"method\":\"not measured: a structure-only trace has no device\"", g_ft_file);
#endif
        std::fputs("}", g_ft_file);
    } else {
        std::fputs("\"name\":", g_ft_file);
        ft_json_str(g_ft_dev_name);
        if (!g_ft_dev_driver.empty()) {
            std::fputs(",\"driver\":", g_ft_file);
            ft_json_str(g_ft_dev_driver);
        }
        std::fputs(",\"bandwidth_gbs\":{\"value\":", g_ft_file);
        std::fprintf(g_ft_file, "%.9g", g_ft_dev_bw);
        std::fputs(",\"method\":", g_ft_file);
        ft_json_str(g_ft_dev_bw_m);
        std::fputs("},\"launch_cost_us\":{\"value\":", g_ft_file);
        std::fprintf(g_ft_file, "%.9g", g_ft_dev_lc);
#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 6)
        std::fputs(",\"method\":", g_ft_file);
        ft_json_str(g_ft_dev_lc_m);
#endif
        fputc('}', g_ft_file);
    }

    std::fputs("},\"run\":{", g_ft_file);

    // a key set by the producer is followed by a comma; the first one is not
    bool comma = false;

    for (size_t i = 0; i < g_ft_run.size(); i++) {
        if (comma) {
            fputc(',', g_ft_file);
        }
        comma = true;
        ft_json_str(g_ft_run[i].first);
        fputc(':', g_ft_file);

        // a value stored from a text is a string, one stored from a number is a number
        if (g_ft_run[i].second.empty() || g_ft_run[i].second[0] == '"' ||
            (g_ft_run[i].second[0] >= '0' && g_ft_run[i].second[0] <= '9') || g_ft_run[i].second[0] == '-') {
            bool number = g_ft_run[i].second[0] != '"';
            if (number) {
                for (size_t k = (g_ft_run[i].second[0] == '-' ? 1 : 0); k < g_ft_run[i].second.size(); k++) {
                    if (g_ft_run[i].second[k] < '0' || g_ft_run[i].second[k] > '9') {
                        number = false;
                        break;
                    }
                }
            }
            if (number && !g_ft_run[i].second.empty()) {
                std::fputs(g_ft_run[i].second.c_str(), g_ft_file);
            } else {
                ft_json_str(g_ft_run[i].second);
            }
        } else {
            ft_json_str(g_ft_run[i].second);
        }
    }

    if (cfg->flags) {
        std::fputs(comma ? ",\"flags\":" : "\"flags\":", g_ft_file);
        ft_json_str(cfg->flags);
        comma = true;
    }

    std::fprintf(g_ft_file, "%s\"warm\":%s", comma ? "," : "", cfg->skip > 0 ? "true" : "false");
    std::fprintf(g_ft_file, ",\"steps\":%d", cfg->steps);
    std::fprintf(g_ft_file, ",\"skip\":%d", cfg->skip);

    if (g_ft_depth_set) {
        std::fprintf(g_ft_file, ",\"depth_tokens\":%lld", (long long) g_ft_depth);
    }

    fputc('}', g_ft_file);   // the run object

    // 0285: the catalogue after the run object, in call order; reason and switch only where they are not empty
    if (!g_ft_fusions.empty()) {
        std::fputs(",\"fusion_catalogue\":[", g_ft_file);

        for (size_t i = 0; i < g_ft_fusions.size(); i++) {
            const ft_fusion & e = g_ft_fusions[i];

            std::fputs(i ? ",{\"name\":" : "{\"name\":", g_ft_file);
            ft_json_str(e.name);
            std::fputs(",\"chains\":", g_ft_file);
            std::fputs(e.chains.c_str(), g_ft_file);
            std::fputs(e.state == (int) GGML_FTRACE_FUSION_ON  ? ",\"state\":\"on\"" :
                       e.state == (int) GGML_FTRACE_FUSION_OFF ? ",\"state\":\"off\"" : ",\"state\":\"downgraded\"",
                       g_ft_file);

            bool with_reason = !e.reason.empty();
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 16
            with_reason = with_reason && e.state != (int) GGML_FTRACE_FUSION_DOWNGRADED;   // arm 16: a downgrade's reason dropped
#endif
            if (with_reason) {
                std::fputs(",\"reason\":", g_ft_file);
                ft_json_str(e.reason);
            }
            if (!e.sw.empty()) {
                std::fputs(",\"switch\":", g_ft_file);
                ft_json_str(e.sw);
            }
            fputc('}', g_ft_file);
        }

        fputc(']', g_ft_file);
    }

    std::fputs("}\n", g_ft_file);

    g_ft_header_written = true;
}

// the phase of one graph call, the step it belongs to, and whether the window records it. The phase the producer
// named decides which counter a graph runs in; only a phase it left to the writer falls back to the ubatch's rows,
// and rows alone decide nothing about a phase (a verify of four rows is a verify, a draft of one row is a draft).
static int ft_phase_bucket(const char * name) {
    if (std::strcmp(name, "prefill") == 0) {
        return (int) GGML_FTRACE_PHASE_PREFILL;
    }

    if (std::strcmp(name, "decode") == 0) {
        return (int) GGML_FTRACE_PHASE_DECODE;
    }

    if (std::strcmp(name, "mtp") == 0) {
        return (int) GGML_FTRACE_PHASE_MTP;
    }

    if (std::strcmp(name, "dspark-verify") == 0) {
        return (int) GGML_FTRACE_PHASE_DSPARK_VERIFY;
    }

    return (int) GGML_FTRACE_PHASE_OTHER;
}

static bool ft_begin(const struct ggml_ftrace_config * cfg, enum ggml_ftrace_phase phase, int64_t n_rows,
                     int64_t pos0, uint64_t gen) {
    const char * name = ggml_ftrace_phase_name(phase, n_rows);

    const int bucket = ft_phase_bucket(name);

    bool new_step = !g_ft_have_call || gen != g_ft_prev_gen || std::strcmp(name, g_ft_prev_name.c_str()) != 0;

#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 9
    // arm 9: every call is a new step
    new_step = true;
#endif

    g_ft_have_call = true;
    g_ft_prev_gen  = gen;
    g_ft_prev_name = name;
    g_ft_name      = name;
    g_ft_bucket    = bucket;

    if (new_step) {
        g_ft_step    = g_ft_counter[bucket]++;
        g_ft_split   = 0;
        g_ft_id_base = 0;
        g_ft_ids.clear();

#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 8
        // arm 8: the window ignores the skip
        const int skip = 0;
#else
        const int skip = cfg->skip;
#endif
        g_ft_step_rec = (skip <= g_ft_step) && (g_ft_step < skip + cfg->steps);
    } else {
        g_ft_split++;
    }

    if (!g_ft_step_rec) {
        return false;
    }

    if (g_ft_depth_set == false && gen > 0) {
        g_ft_depth     = pos0;
        g_ft_depth_set = true;
    }

    if (!g_ft_file) {
        if (g_ft_open_failed) {
            g_ft_step_rec = false;
            return false;
        }

        g_ft_file = std::fopen(cfg->path, "w");

        if (!g_ft_file) {
            GGML_LOG_WARN("ggml_ftrace: cannot open %s (%s): no trace is written\n", cfg->path, strerror(errno));
            g_ft_open_failed = true;
            g_ft_stopped     = true;
            g_ft_step_rec    = false;
            return false;
        }

        ft_header(cfg);
    }

    return true;
}

bool ggml_ftrace_graph_begin(void) {
    std::lock_guard<std::mutex> lock(g_ft_mtx);

    const struct ggml_ftrace_config * cfg = ggml_ftrace_config_env();

    if (!cfg->enabled || g_ft_stopped) {
        return false;
    }

    int64_t rows = 0, pos0 = -1;
    const uint64_t gen = ggml_ftrace_get_ubatch(&rows, &pos0);

    g_ft_writes = ft_begin(cfg, ggml_ftrace_get_phase(), gen > 0 ? rows : 0, pos0, gen);

    return g_ft_writes;
}

static void ft_graph_end(const struct ggml_cgraph * cgraph, const struct ggml_ftrace_node * nodes,
                         const char * unattributed_json, double unattributed_device_us) {
    if (!g_ft_writes || !cgraph || !g_ft_file) {
        return;
    }

    g_ft_writes = false;

    const int n_nodes = cgraph->n_nodes;

    // an empty node runs nothing: it is counted up front, because the count belongs to the graph and not to
    // the records written before it
    int omitted = 0;

#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 3)
    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (node && ggml_is_empty(node)) {
            omitted++;
        }
    }
#endif

    bool first  = true;
    bool bad    = false;

    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (!node) {
            continue;
        }

        const bool view = ft_is_view(node->op);

        if (ggml_is_empty(node)) {
            // the empty node is counted above and not written
#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 3)
            continue;
#endif
        }

        if (view) {
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 2
            // arm 2: a view-class node is not written and does not enter the map
            continue;
#endif
            (void) view;
        }

        char id[32];

        std::snprintf(id, sizeof(id), "n%zu", g_ft_id_base + (size_t) i);

        std::fputs("{\"record\":\"node\",\"phase\":", g_ft_file);
        ft_json_str(g_ft_name);
        std::fprintf(g_ft_file, ",\"step\":%d,\"id\":", g_ft_step);
        ft_json_str(id);
        std::fputs(",\"op\":", g_ft_file);
        ft_json_str(ggml_op_desc(node));
        std::fputs(",\"dtype\":", g_ft_file);
        ft_json_str(ggml_type_name(node->type));
        std::fputs(",\"ne\":", g_ft_file);
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 7
        // arm 7: the shape is written outermost first
        ft_json_shape(node->ne, true);
#else
        ft_json_shape(node->ne, false);
#endif
        std::fputs(",\"nb\":", g_ft_file);
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 7
        ft_json_shape(node->nb, true);
#else
        ft_json_shape(node->nb, false);
#endif

        std::fputs(",\"inputs\":[", g_ft_file);
        bool any = false;

        for (int k = 0; k < GGML_MAX_SRC; k++) {
            struct ggml_tensor * src = node->src[k];

            // ggml_cast sets result->src[1] = result (ggml.c:3676): a node is not one of its own inputs
            // and a self-reference has no legal form here - neither an earlier id nor a distinct leaf.
            if (!src || src == node) {
                continue;
            }
            if (any) {
                fputc(',', g_ft_file);
            }
            any = true;
            ft_input(src);
        }
        std::fputs("]", g_ft_file);

        std::fprintf(g_ft_file, ",\"view\":%s", view ? "true" : "false");
        std::fprintf(g_ft_file, ",\"inplace\":%s", (!view && node->view_src) ? "true" : "false");

        if (view) {
            std::fputs(",\"view_of\":", g_ft_file);
            if (node->src[0]) {
                ft_ref(node->src[0]);
            } else {
                std::fputs("null", g_ft_file);
            }
            std::fprintf(g_ft_file, ",\"view_offs\":%lld", (long long) node->view_offs);
        } else if (node->view_src) {
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                struct ggml_tensor * src = node->src[k];

                if (!src) {
                    continue;
                }
                if ((src->view_src ? src->view_src : src) == node->view_src) {
                    std::fputs(",\"inplace_of\":", g_ft_file);
                    ft_ref(src);
                    break;
                }
            }
        }

        std::fputs(",\"kernel\":", g_ft_file);

        const struct ggml_ftrace_node * n = nodes ? &nodes[i] : NULL;

        if (view) {
            std::fputs("null,\"device_us\":null,\"device_us_absent\":\"view\"", g_ft_file);
        } else if (n && n->fused_group && !n->fused_lead) {
            std::fputs("null,\"device_us\":null,\"device_us_absent\":\"fused-member\"", g_ft_file);
            std::fputs(",\"fused\":", g_ft_file);
            ft_fused(n);
            std::fprintf(g_ft_file, ",\"launches\":%d", n->launches);
        } else if (n && n->kernel) {
            ft_json_str(n->kernel);
            if (n->device_us >= 0) {
                std::fprintf(g_ft_file, ",\"device_us\":%.9g", n->device_us);
            } else {
                std::fputs(",\"device_us\":null,\"device_us_absent\":\"not-measured\"", g_ft_file);
            }
            std::fprintf(g_ft_file, ",\"launches\":%d", n->launches);
            if (n->fused_group) {
                std::fputs(",\"fused\":", g_ft_file);
                ft_fused(n);
            }
            if (n->kernels_json) {
                std::fprintf(g_ft_file, ",\"ggml.kernels\":%s", n->kernels_json);
            }
        } else if (!n) {
            // structure-only: a computing node's kernel is named by what it is
            if (node->op == GGML_OP_NONE) {
                std::fputs("null", g_ft_file);
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "unmeasured:%s", ggml_op_desc(node));
                ft_json_str(buf);
            }
            std::fputs(",\"device_us\":null,\"device_us_absent\":\"not-measured\"", g_ft_file);
        } else {
            std::fputs("null", g_ft_file);
            std::fputs(",\"device_us\":null,\"device_us_absent\":\"not-measured\"", g_ft_file);
        }

        const char * tname = ggml_get_name(node);

        if (tname && tname[0]) {
            std::fputs(",\"name\":", g_ft_file);
            ft_json_str(tname);
        }

        if (n && n->skipped) {
            std::fputs(",\"ggml.skipped\":", g_ft_file);
            ft_json_str(n->skipped);
        }

        if (first) {
            first = false;

            std::fprintf(g_ft_file, ",\"ggml.split\":%d", g_ft_split);
            std::fprintf(g_ft_file, ",\"ggml.graph_nodes\":%d", n_nodes);
            std::fprintf(g_ft_file, ",\"ggml.omitted_empty\":%d", omitted);

            const int64_t rows = g_ft_ubatch_rows.load();

            if (g_ft_ubatch_gen.load() > 0) {
                std::fprintf(g_ft_file, ",\"ggml.rows\":%lld", (long long) rows);
                std::fprintf(g_ft_file, ",\"ggml.pos0\":%lld", (long long) g_ft_ubatch_pos0.load());
            }

            if (unattributed_json) {
                std::fprintf(g_ft_file, ",\"ggml.unattributed_launches\":%s", unattributed_json);
                if (unattributed_device_us >= 0) {
                    std::fprintf(g_ft_file, ",\"ggml.unattributed_device_us\":%.9g", unattributed_device_us);
                } else {
                    std::fputs(",\"ggml.unattributed_device_us\":null", g_ft_file);
                }
            }
        }

        fputc('}', g_ft_file);
        fputc('\n', g_ft_file);

        g_ft_ids[node] = id;

        if (ferror(g_ft_file)) {
            GGML_LOG_WARN("ggml_ftrace: writing %s failed (%s): the trace stops at %s/%d\n",
                          ggml_ftrace_config_env()->path, strerror(errno), g_ft_name.c_str(), g_ft_step);
            std::fclose(g_ft_file);
            g_ft_file    = NULL;
            g_ft_stopped = true;
            bad          = true;
            break;
        }

    }

    if (!bad) {
        std::fflush(g_ft_file);

        if (ferror(g_ft_file)) {
            GGML_LOG_WARN("ggml_ftrace: writing %s failed (%s): the trace stops at %s/%d\n",
                          ggml_ftrace_config_env()->path, strerror(errno), g_ft_name.c_str(), g_ft_step);
            std::fclose(g_ft_file);
            g_ft_file    = NULL;
            g_ft_stopped = true;
        }
    }

    if (!bad) {
        g_ft_id_base += (size_t) n_nodes;
    }
}

void ggml_ftrace_graph_end(const struct ggml_cgraph * cgraph, const struct ggml_ftrace_node * nodes,
                           const char * unattributed_json, double unattributed_device_us) {
    std::lock_guard<std::mutex> lock(g_ft_mtx);

    ft_graph_end(cgraph, nodes, unattributed_json, unattributed_device_us);
}

bool ggml_ftrace_structure_graph(const struct ggml_cgraph * cgraph, enum ggml_ftrace_phase phase) {
    std::lock_guard<std::mutex> lock(g_ft_mtx);

    const struct ggml_ftrace_config * cfg = ggml_ftrace_config_env();

    if (!cfg->enabled || g_ft_stopped) {
        return false;
    }

    int64_t rows = 0, pos0 = -1;
    const uint64_t gen = ggml_ftrace_get_ubatch(&rows, &pos0);

    g_ft_writes = ft_begin(cfg, phase, gen > 0 ? rows : 0, pos0, gen);

    if (!g_ft_writes) {
        return false;
    }

    ft_graph_end(cgraph, NULL, NULL, -1.0);

    return true;
}

void ggml_ftrace_close(void) {
    std::lock_guard<std::mutex> lock(g_ft_mtx);

    if (g_ft_file) {
        std::fflush(g_ft_file);
        std::fclose(g_ft_file);
        g_ft_file = NULL;
    }

    g_ft_stopped = true;
}

// The device side of the trace - ggml_cl_ftrace_* - lives with the adapter that owns the queues and the
// events, in ggml/src/ggml-opencl/ggml-opencl.cpp (0278). It calls the entry points above and nothing else.
