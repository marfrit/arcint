#pragma once
// 0276: the Fusionator trace (fusionator-trace v1): the knob, the producer's phase, the record writer.
// Off by default. A backend calls ggml_ftrace_graph_begin / _end around its graph; a CPU tool calls
// ggml_ftrace_structure_graph. Nothing is written unless the knob names a file.
#include "ggml.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_ftrace_phase {
    GGML_FTRACE_PHASE_AUTO = 0,       // not set by the producer: rows > 1 prefill, rows == 1 decode, else other
    GGML_FTRACE_PHASE_PREFILL,
    GGML_FTRACE_PHASE_DECODE,
    GGML_FTRACE_PHASE_MTP,
    GGML_FTRACE_PHASE_DSPARK_VERIFY,
    GGML_FTRACE_PHASE_OTHER,
    GGML_FTRACE_PHASE_COUNT
};

struct ggml_ftrace_config {
    bool         enabled;       // the trace text is set and not empty
    const char * path;          // the trace text when enabled, else NULL
    int          steps;         // graphs recorded a phase: 1..1000000, default 2
    int          skip;          // graphs of a phase skipped before recording: 0..1000000, default 0
    const char * flags;         // the flags text (may be empty), NULL when unset
    bool         empty_trace;   // the trace text is set and empty
    bool         bad_steps;     // the steps text is set and is not a count 1..1000000
    bool         bad_skip;      // the skip text is set and is not a count 0..1000000
};

// PURE: the four knob texts (NULL = unset): the trace file, steps, skip, flags
GGML_API struct ggml_ftrace_config ggml_ftrace_config_parse(const char * trace, const char * steps, const char * skip, const char * flags);
// the process's knob: read once from the environment through ggml_ftrace_config_parse; its log lines once
GGML_API const struct ggml_ftrace_config * ggml_ftrace_config_env(void);

// PURE: the schema's phase text: "prefill", "decode", "mtp", "dspark-verify" or "other"
GGML_API const char * ggml_ftrace_phase_name(enum ggml_ftrace_phase phase, int64_t n_rows);
// the producer's phase, process-wide; a value other than AUTO..OTHER is stored as OTHER
GGML_API void                   ggml_ftrace_set_phase(enum ggml_ftrace_phase phase);
GGML_API enum ggml_ftrace_phase ggml_ftrace_get_phase(void);
// llama's ubatch, once before its graph is computed: its rows and first position
GGML_API void     ggml_ftrace_begin_ubatch(int64_t n_rows, int64_t pos0);
// the number of begin_ubatch calls so far; the last call's rows and pos0 (0 and -1 before the first)
GGML_API uint64_t ggml_ftrace_get_ubatch(int64_t * n_rows, int64_t * pos0);

// the header's run facts; the first value set for a key stays
GGML_API void ggml_ftrace_set_run_str(const char * key, const char * value);
GGML_API void ggml_ftrace_set_run_int(const char * key, int64_t value);

struct ggml_ftrace_device {
    const char * name;
    const char * driver;              // NULL: not written
    double       bandwidth_gbs;
    const char * bandwidth_method;
    double       launch_cost_us;
    const char * launch_cost_method;
};
// the traced device and its backend's name; never set: the structure-only placeholder
GGML_API void ggml_ftrace_set_device(const char * backend, const struct ggml_ftrace_device * dev);

// 0284: a backend's declared fusions (fusion_catalogue, fusionator-trace 1.1): one call a fusion, before the
// first recorded graph; the header then says "1.1" and lists them in call order. Unset knob: nothing happens.
enum ggml_ftrace_fusion_state {
    GGML_FTRACE_FUSION_ON = 0,
    GGML_FTRACE_FUSION_OFF,
    GGML_FTRACE_FUSION_DOWNGRADED,
};
struct ggml_ftrace_fusion {
    const char *                  name;          // the fused.name its groups carry
    const char *                  chains_json;   // the chains as JSON text, written verbatim
    enum ggml_ftrace_fusion_state state;
    const char *                  reason;        // NULL or "": none (DOWNGRADED needs one)
    const char *                  switch_text;   // NULL or "": not written
};
GGML_API void ggml_ftrace_add_fusion(const struct ggml_ftrace_fusion * f);

struct ggml_ftrace_node {
    const char * kernel;        // the node's first launch's kernel name; NULL: no launch
    const char * kernels_json;  // NULL, or {"name":count,...} when the node launched more than one distinct kernel
    int          launches;
    double       device_us;     // < 0: not measured
    const char * fused_group;   // NULL: not part of a fused launch
    const char * fused_name;
    bool         fused_lead;
    const char * skipped;       // NULL, "no-compute-flag" or "gdn-prepass"
};
// a backend's graph: begin before its node loop (true: this graph is recorded), end after it with one entry a node
GGML_API bool ggml_ftrace_graph_begin(void);
GGML_API void ggml_ftrace_graph_end(const struct ggml_cgraph * cgraph, const struct ggml_ftrace_node * nodes,
                                    const char * unattributed_json, double unattributed_device_us);
// the structure-only mode: begin + end without node data, with this phase
GGML_API bool ggml_ftrace_structure_graph(const struct ggml_cgraph * cgraph, enum ggml_ftrace_phase phase);
// flush and close the trace file; a second call does nothing
GGML_API void ggml_ftrace_close(void);

#ifdef __cplusplus
}
#endif
