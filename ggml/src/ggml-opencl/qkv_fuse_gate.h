// qkv_fuse_gate.h - the merged q/k/v matvec's eligibility at the graph site, as one pure
// function (no OpenCL call, no backend state), so a CPU test can feed it mock registries.
//
// The op writes one destination tensor, three row bands: the layer's q, k and v projections
// in that order. A backend that does not declare the capability has no such store and would
// run neither the merged launch nor anything else with it, so absent means today's three
// nodes: a backend without the name (another GPU backend, a remote one, an older build of
// this one), a layer on the CPU, a layer with no device. So a CPU-only run with the knob set
// builds the graph it builds without it.
//
// The op serves one column: the merged launch writes one band of q, k and v for one token, a
// decode step. At more than one token the three projections are prefill work, and there the op is
// the slower form - one binary, switch off against on: a decode step gains 6.1 % with it, pp512
// loses 38 %. The 2-to-16 column band's gain was measured against a dense tile floor that was worse
// than the chain (the tile's own default, see the dense q5_0 column rule), so it is no argument for
// prefill. One column is the rule here; the graph builds today's three nodes above it.
#include <stdint.h>
#include <stdlib.h>

#include "ggml.h"

#define GGML_QKV_FUSE_CAPABILITY_PROC "ggml_backend_opencl_qkv_fuse"

// the columns the op serves: one, a decode step (a graph's n_tokens)
#define GGML_QKV_FUSE_MAX_COLS 1

static inline int ggml_qkv_fuse_cols_served(int64_t n_cols) {
    return n_cols == GGML_QKV_FUSE_MAX_COLS;
}

// the weights the capability's kernel serves: three q5_0 bands in one flat matvec. A layer of
// another type was never a candidate - the dispatcher says so without a DOWNGRADE line, since no
// fusion was lost there.
static inline int ggml_qkv_fuse_type_served(enum ggml_type t) {
    return t == GGML_TYPE_Q5_0;
}

// The knob, read once: GGML_OPENCL_FUSE_QKV_MUL=0 builds today's three nodes even where the
// capability is there; unset (or anything that atoi reads as nonzero) leaves the capability alone.
static inline int ggml_qkv_fuse_knob_on(void) {
    static int on = -1;
    if (on < 0) {
        const char * v = getenv("GGML_OPENCL_FUSE_QKV_MUL");
        on = (v == NULL || *v == '\0') ? 1 : (atoi(v) != 0);
    }
    return on;
}

static inline int ggml_qkv_fuse_layer_attaches(ggml_backend_dev_t dev) {
    if (dev == NULL) return 0;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != NULL && ggml_backend_reg_get_proc_address(reg, GGML_QKV_FUSE_CAPABILITY_PROC) != NULL;
}

// What the graph builder does after it has built the op: it emits it only if `backend` is the
// layer's own backend (backend_is_layers: the scheduler has a backend for the layer's device -
// otherwise the op would run somewhere else) and that backend's supports_op accepts exactly
// this op. Returns 1 when the caller keeps the op, 0 when it builds today's three nodes. The
// one place this is decided: the model's build_qkv calls it, and the unit test calls it with
// mock registries and a graph of its own.
static inline int ggml_qkv_fuse_settle(struct ggml_tensor * op, ggml_backend_t backend, int backend_is_layers) {
    return backend != NULL && backend_is_layers && ggml_backend_supports_op(backend, op);
}