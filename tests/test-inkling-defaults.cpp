// 0263 (test, red first): Inkling 2 Mini's four fused arms are environment switches, and today an
// unset switch means off - so a user who sets none gets the slow graph, while the production unit
// sets all four. The item: with no switch set, Inkling reads exactly what the unit's value reads.
// Only the unset case changes; every SET text keeps the meaning it has today.
//
// The rows are that rule, ONE CHECK a (function, text), and every FAIL line names the switch, the
// function and the text ("(unset)" for a NULL pointer, "(empty)" for the empty text):
//   GGML_OPENCL_DEPTH_MIX      ggml_depth_mix_switch / ggml_depth_mix_fold_switch      (ggml.c)
//   GGML_OPENCL_LOOP_CONTROL   ggml_loop_control_mode / _min_rows / _small_on / _all_layers (ggml.c)
//   GGML_OPENCL_FA_PORT        fa_port_switch                                          (fa_port_gate.h)
//   GGML_OPENCL_FA_PORT_SPLIT  fa_port_split_switch(text, force)                       (fa_port_gate.h)
// 104 checks: 16 texts x 4 loop-control functions, 9 x 2 depth-mix functions, 10 FA_PORT texts,
// 12 FA_PORT_SPLIT (text, force) pairs. What an unknown text reads is not this cell's: 0274 gives
// the four switches one text rule, and test-inkling-switch-parse.cpp holds those rows (the
// canonical text, the unknown flag, and the switch's functions on it).
//
// PATH or RULE. The six ggml functions are what the product reads: the model
// (src/models/inkling2.cpp), the graph inputs (src/llama-graph.cpp) and the OpenCL backend
// (ggml/src/ggml-opencl/ggml-opencl.cpp) each call one of them - the port's three readers and the
// key split's one since 0268 - so every row here is a PATH test: the value asserted is the value
// those sites compute on the text they are handed. What the texts themselves may be is 0274's
// rule, and its rows are test-inkling-switch-parse.cpp's; the sites' shape is the source cell
// tests/python/test_inkling_defaults_sites.py's.
//
// Red by design at this commit, exactly the unset rows: the tree still carries the 1.8.4 bodies of
// the six ggml functions and the 1.8.4 parse as the stub of the two fa_port functions. 8 checks
// fail - loop-control unset (mode, min_rows, small_on; all_layers is false before and after),
// depth-mix unset (switch, fold), FA_PORT unset, and FA_PORT_SPLIT unset with force 0 and force -1.
// The summary is "inkling defaults: 104 checks, 8 failed".
//
// The functions take the text: no getenv and no setenv in this file. No device.
#include "ggml.h"
#include "../ggml/src/ggml-opencl/fa_port_gate.h"   // the port's and the key split's switch, pure (no OpenCL)

#include <cstdio>
#include <cstring>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: dflt "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// how a text is named in a FAIL line
static const char * shown(const char * v) {
    return v == nullptr ? "(unset)" : (v[0] == '\0' ? "(empty)" : v);
}

// -----------------------------------------------------------------------------------------
// GGML_OPENCL_LOOP_CONTROL: mode, the model's least row count, whether <= 8 rows take the small
// pair, whether the model's layer guard is lifted. Unset is f32: mode 1, least rows 1, the small
// pair on, the layer guard kept. "0" and "off" are off; an unknown text is -1 (the arm off, the
// WARN a run of the product prints, not this cell).
// -----------------------------------------------------------------------------------------
struct lc_row { const char * text; int mode; int rows; bool small; bool all; };
static const lc_row LC[] = {
    { nullptr,      1, 1, true,  false },   // unset is the unit's value: f32
    { "0",          0, 0, false, false },
    { "off",        0, 0, false, false },
    { "1",          1, 1, true,  false },
    { "f32",        1, 1, true,  false },
    { "all-layers", 1, 1, true,  true  },
    { "f32-t2",     1, 2, true,  false },
    { "f32-prompt", 1, 9, true,  false },
    { "f32-onewg",  1, 1, false, false },
    { "bf16",       2, 9, false, false },
    { "BF16",      -1, 0, false, false },
    { "F32",       -1, 0, false, false },
    { "f32-t3",    -1, 0, false, false },
    { "on",        -1, 0, false, false },
    { "2",         -1, 0, false, false },
    { "",          -1, 0, false, false },
};

static void check_loop_control() {
    for (const lc_row & r : LC) {
        const int m = ggml_loop_control_mode(r.text);
        CHECK(m == r.mode, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_mode: want %d, got %d",
              shown(r.text), r.mode, m);
        const int rows = ggml_loop_control_min_rows(r.text);
        CHECK(rows == r.rows, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_min_rows: want %d, got %d",
              shown(r.text), r.rows, rows);
        const int small = (int) ggml_loop_control_small_on(r.text);
        CHECK(small == (int) r.small, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_small_on: want %d, got %d",
              shown(r.text), (int) r.small, small);
        const int all = (int) ggml_loop_control_all_layers(r.text);
        CHECK(all == (int) r.all, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_all_layers: want %d, got %d",
              shown(r.text), (int) r.all, all);
    }
}

// -----------------------------------------------------------------------------------------
// GGML_OPENCL_DEPTH_MIX: unset is on with the fold. Exactly "0" and "off" are off; any other text
// is on, and "nofold" is the arm on without the folded output norm.
// -----------------------------------------------------------------------------------------
struct dm_row { const char * text; bool on; bool fold; };
static const dm_row DM[] = {
    { nullptr,  true,  true  },   // unset is the unit's value: the arm and the fold
    { "0",      false, false },
    { "off",    false, false },
    { "1",      true,  true  },
    { "on",     true,  true  },
    { "",       true,  true  },
    { "OFF",    true,  true  },
    { "2",      true,  true  },
    { "nofold", true,  false },
};

static void check_depth_mix() {
    for (const dm_row & r : DM) {
        const int on = (int) ggml_depth_mix_switch(r.text);
        CHECK(on == (int) r.on, "GGML_OPENCL_DEPTH_MIX %s ggml_depth_mix_switch: want %d, got %d",
              shown(r.text), (int) r.on, on);
        const int fold = (int) ggml_depth_mix_fold_switch(r.text);
        CHECK(fold == (int) r.fold, "GGML_OPENCL_DEPTH_MIX %s ggml_depth_mix_fold_switch: want %d, got %d",
              shown(r.text), (int) r.fold, fold);
    }
}

// -----------------------------------------------------------------------------------------
// GGML_OPENCL_FA_PORT: unset is on. A text whose atoi is 0 is off ("0", "off", the empty text,
// "on", "x"); a text whose atoi is not 0 is on.
// -----------------------------------------------------------------------------------------
struct fp_row { const char * text; int want; };
static const fp_row FP[] = {
    { nullptr, 1 },   // unset is the unit's value: the port is on
    { "0",     0 },
    { "off",   0 },
    { "",      0 },
    { "on",    0 },
    { "x",     0 },
    { "1",     1 },
    { "2",     1 },
    { "-1",    1 },
    { "1x",    1 },
};

static void check_fa_port() {
    for (const fp_row & r : FP) {
        const int on = fa_port_switch(r.text);
        CHECK(on == r.want, "GGML_OPENCL_FA_PORT %s fa_port_switch: want %d, got %d", shown(r.text), r.want, on);
    }
}

// -----------------------------------------------------------------------------------------
// GGML_OPENCL_FA_PORT_SPLIT: unset is on; a text whose atoi is 0 is off unless the tests'
// GGML_OPENCL_FA_PORT_SPLIT_FORCE is greater than 0, which is on whatever the text.
// -----------------------------------------------------------------------------------------
struct fs_row { const char * text; int force; int want; };
static const fs_row FS[] = {
    { nullptr,  0,  1 },   // unset is the unit's value: the split is on
    { nullptr, -1,  1 },
    { nullptr,  3,  1 },
    { "0",      0,  0 },
    { "off",    0,  0 },
    { "",       0,  0 },
    { "on",     0,  0 },
    { "1",      0,  1 },
    { "2",      0,  1 },
    { "0",      1,  1 },   // FORCE > 0 turns it on whatever the text
    { "off",    4,  1 },
    { "0",     -1,  0 },   // FORCE <= 0 is no force
};

static void check_fa_port_split() {
    for (const fs_row & r : FS) {
        const int on = fa_port_split_switch(r.text, r.force);
        CHECK(on == r.want, "GGML_OPENCL_FA_PORT_SPLIT %s force %d fa_port_split_switch: want %d, got %d",
              shown(r.text), r.force, r.want, on);
    }
}

int main() {
    check_loop_control();
    check_depth_mix();
    check_fa_port();
    check_fa_port_split();
    std::printf("inkling defaults: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0 ? 1 : 0;
}
