// 0274 (test, red first): one text rule for Inkling 2 Mini's four switches. Today the four read
// three different rules - DEPTH_MIX is on for any text but "0"/"off", LOOP_CONTROL warns and turns
// the arm off for a text it does not know, and the port's two switches read atoi, so
// GGML_OPENCL_FA_PORT=on turns the port OFF while GGML_OPENCL_DEPTH_MIX=on turns the mix on. The
// decision: every switch reads the same words, a mode word of its own keeps its 1.8.4 meaning,
// letter case never matters, and any other text is one WARN a switch a process and then EXACTLY
// the unset behaviour.
//
// The rows are that rule, ONE CHECK a (switch, text, quantity):
//   (a) the canonical text of ggml_inkling_switch_value - NULL for unset and for a text that is not
//       a value, "1" for an on word, "0" for an off word, the switch's own mode word in lower case;
//   (b) the unknown flag - true exactly for the texts that are no value of THIS switch;
//   (c) the switch's own functions applied to that canonical text: ggml_depth_mix_switch /
//       ggml_depth_mix_fold_switch, ggml_loop_control_mode / _min_rows / _small_on / _all_layers,
//       fa_port_switch, fa_port_split_switch(value, 0).
// 523 checks: 32 texts x (2 + 2) DEPTH_MIX, x (2 + 4) LOOP_CONTROL, x (2 + 1) FA_PORT,
// x (2 + 1) FA_PORT_SPLIT, 7 (text, force) rows of the key split's FORCE knob, and 4 names.
//
// PATH or RULE. At this commit this is a RULE test: ggml_inkling_switch_value is the stub that
// hands the text on as it is, and every reader site still calls getenv itself, so no product path
// reaches these rows yet. It becomes a PATH test of the product's parse when the sites hand their
// per-switch function ggml_inkling_switch_env(<switch>) - which the source cell
// tests/python/test_inkling_defaults_sites.py demands, and which the site cell
// tests/python/test_inkling_switch_sites_run.py measures through the model's own reader sites.
// The (c) rows are a path test of the six per-switch functions already: they are what the model
// and the backend call, on the texts the helper can hand them.
//
// Red by design at this commit: 273 of the 523 checks fail - (a) 109, (b) 59, (c) 104, force 1.
// The summary is "inkling switch parse: 523 checks, 273 failed".
//
// The functions take the text: no getenv and no setenv in this file. No device.
#include "ggml.h"
#include "../ggml/src/ggml-opencl/fa_port_gate.h"   // the port's and the key split's switch, pure (no OpenCL)

#include <cstdio>
#include <cstring>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: swparse "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// how a text is named in a FAIL line
static const char * shown(const char * v) {
    return v == nullptr ? "(unset)" : (v[0] == '\0' ? "(empty)" : v);
}

// -----------------------------------------------------------------------------------------
// the 32 texts every switch reads: 23 that are the same for all four (unset, the on words, the
// off words, and eight that are no value of any switch), and 9 mode words. A mode word belongs
// to ONE switch; for the other three it is no value at all. Letter case never matters.
// -----------------------------------------------------------------------------------------
enum tx_class { TX_UNSET, TX_ON, TX_OFF, TX_UNKNOWN, TX_MODE };

struct tx_row {
    const char * text;
    tx_class     cls;
    const char * mode;   // a mode word's lower-case spelling, else nullptr
};

static const tx_row TEXTS[] = {
    { nullptr,      TX_UNSET,   nullptr },
    // the on words
    { "1",          TX_ON,      nullptr },
    { "on",         TX_ON,      nullptr },
    { "true",       TX_ON,      nullptr },
    { "yes",        TX_ON,      nullptr },
    { "ON",         TX_ON,      nullptr },
    { "True",       TX_ON,      nullptr },
    { "YES",        TX_ON,      nullptr },
    // the off words
    { "0",          TX_OFF,     nullptr },
    { "off",        TX_OFF,     nullptr },
    { "false",      TX_OFF,     nullptr },
    { "no",         TX_OFF,     nullptr },
    { "OFF",        TX_OFF,     nullptr },
    { "False",      TX_OFF,     nullptr },
    { "NO",         TX_OFF,     nullptr },
    // no value of any switch: the empty text, a word that is almost one, a number that is neither
    // 0 nor 1, and the two texts a trim would accept (there is no trimming)
    { "",           TX_UNKNOWN, nullptr },
    { "bogus",      TX_UNKNOWN, nullptr },
    { "2",          TX_UNKNOWN, nullptr },
    { "-1",         TX_UNKNOWN, nullptr },
    { " 1",         TX_UNKNOWN, nullptr },
    { "1 ",         TX_UNKNOWN, nullptr },
    { "onn",        TX_UNKNOWN, nullptr },
    { "x",          TX_UNKNOWN, nullptr },
    // the mode words, two of them in another letter case
    { "nofold",     TX_MODE,    "nofold"     },
    { "f32",        TX_MODE,    "f32"        },
    { "bf16",       TX_MODE,    "bf16"       },
    { "f32-t2",     TX_MODE,    "f32-t2"     },
    { "f32-prompt", TX_MODE,    "f32-prompt" },
    { "f32-onewg",  TX_MODE,    "f32-onewg"  },
    { "all-layers", TX_MODE,    "all-layers" },
    { "NOFOLD",     TX_MODE,    "nofold"     },
    { "BF16",       TX_MODE,    "bf16"       },
};

static const int N_TEXTS = (int) (sizeof(TEXTS)/sizeof(TEXTS[0]));

// is this mode word one of THIS switch's own?
static bool owns(ggml_inkling_switch sw, const char * mode) {
    switch (sw) {
        case GGML_INKLING_SWITCH_DEPTH_MIX:
            return strcmp(mode, "nofold") == 0;
        case GGML_INKLING_SWITCH_LOOP_CONTROL:
            return strcmp(mode, "f32") == 0 || strcmp(mode, "bf16") == 0 || strcmp(mode, "f32-t2") == 0 ||
                   strcmp(mode, "f32-prompt") == 0 || strcmp(mode, "f32-onewg") == 0 || strcmp(mode, "all-layers") == 0;
        default:
            return false;   // the port and the key split have no mode word
    }
}

// the canonical text the rule asks for, and whether the text is no value of this switch
static const char * want_value(ggml_inkling_switch sw, const tx_row & r, bool & unknown) {
    unknown = false;
    switch (r.cls) {
        case TX_UNSET:   return nullptr;
        case TX_ON:      return "1";
        case TX_OFF:     return "0";
        case TX_UNKNOWN: unknown = true; return nullptr;
        case TX_MODE:    break;
    }
    if (owns(sw, r.mode)) {
        return r.mode;
    }
    unknown = true;
    return nullptr;
}

static bool same_text(const char * a, const char * b) {
    if (a == nullptr || b == nullptr) {
        return a == b;
    }
    return strcmp(a, b) == 0;
}

// -----------------------------------------------------------------------------------------
// what each switch's own functions must read on a canonical text. NULL (unset, and every text
// that is no value) is the switch's default - the production unit's value.
// -----------------------------------------------------------------------------------------
struct dm_want { bool on; bool fold; };
static dm_want dm_expected(const char * c) {
    if (c == nullptr || strcmp(c, "1") == 0) { return { true, true }; }
    if (strcmp(c, "0") == 0)                 { return { false, false }; }
    return { true, false };   // nofold: the arm on, the output norm a node of its own
}

struct lc_want { int mode; int rows; bool small; bool all; };
static lc_want lc_expected(const char * c) {
    if (c == nullptr || strcmp(c, "1") == 0 || strcmp(c, "f32") == 0) { return { 1, 1, true,  false }; }
    if (strcmp(c, "0") == 0)                                          { return { 0, 0, false, false }; }
    if (strcmp(c, "bf16") == 0)                                       { return { 2, 9, false, false }; }
    if (strcmp(c, "f32-t2") == 0)                                     { return { 1, 2, true,  false }; }
    if (strcmp(c, "f32-prompt") == 0)                                 { return { 1, 9, true,  false }; }
    if (strcmp(c, "f32-onewg") == 0)                                  { return { 1, 1, false, false }; }
    return { 1, 1, true, true };   // all-layers: the model's layer guard lifted
}

static int port_expected(const char * c) {
    return c != nullptr && strcmp(c, "0") == 0 ? 0 : 1;
}

// -----------------------------------------------------------------------------------------
// the rows
// -----------------------------------------------------------------------------------------
static void check_depth_mix() {
    for (int i = 0; i < N_TEXTS; i++) {
        const tx_row & r = TEXTS[i];
        bool unknown = false;
        const char * want = want_value(GGML_INKLING_SWITCH_DEPTH_MIX, r, unknown);
        bool got_unknown = false;
        const char * got = ggml_inkling_switch_value(GGML_INKLING_SWITCH_DEPTH_MIX, r.text, &got_unknown);
        CHECK(same_text(got, want), "GGML_OPENCL_DEPTH_MIX %s value: want %s, got %s",
              shown(r.text), shown(want), shown(got));
        CHECK(got_unknown == unknown, "GGML_OPENCL_DEPTH_MIX %s unknown: want %d, got %d",
              shown(r.text), (int) unknown, (int) got_unknown);
        const dm_want w = dm_expected(want);
        const int on = (int) ggml_depth_mix_switch(got);
        CHECK(on == (int) w.on, "GGML_OPENCL_DEPTH_MIX %s ggml_depth_mix_switch: want %d, got %d",
              shown(r.text), (int) w.on, on);
        const int fold = (int) ggml_depth_mix_fold_switch(got);
        CHECK(fold == (int) w.fold, "GGML_OPENCL_DEPTH_MIX %s ggml_depth_mix_fold_switch: want %d, got %d",
              shown(r.text), (int) w.fold, fold);
    }
}

static void check_loop_control() {
    for (int i = 0; i < N_TEXTS; i++) {
        const tx_row & r = TEXTS[i];
        bool unknown = false;
        const char * want = want_value(GGML_INKLING_SWITCH_LOOP_CONTROL, r, unknown);
        bool got_unknown = false;
        const char * got = ggml_inkling_switch_value(GGML_INKLING_SWITCH_LOOP_CONTROL, r.text, &got_unknown);
        CHECK(same_text(got, want), "GGML_OPENCL_LOOP_CONTROL %s value: want %s, got %s",
              shown(r.text), shown(want), shown(got));
        CHECK(got_unknown == unknown, "GGML_OPENCL_LOOP_CONTROL %s unknown: want %d, got %d",
              shown(r.text), (int) unknown, (int) got_unknown);
        const lc_want w = lc_expected(want);
        const int mode = ggml_loop_control_mode(got);
        CHECK(mode == w.mode, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_mode: want %d, got %d",
              shown(r.text), w.mode, mode);
        const int rows = ggml_loop_control_min_rows(got);
        CHECK(rows == w.rows, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_min_rows: want %d, got %d",
              shown(r.text), w.rows, rows);
        const int small = (int) ggml_loop_control_small_on(got);
        CHECK(small == (int) w.small, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_small_on: want %d, got %d",
              shown(r.text), (int) w.small, small);
        const int all = (int) ggml_loop_control_all_layers(got);
        CHECK(all == (int) w.all, "GGML_OPENCL_LOOP_CONTROL %s ggml_loop_control_all_layers: want %d, got %d",
              shown(r.text), (int) w.all, all);
    }
}

static void check_fa_port() {
    for (int i = 0; i < N_TEXTS; i++) {
        const tx_row & r = TEXTS[i];
        bool unknown = false;
        const char * want = want_value(GGML_INKLING_SWITCH_FA_PORT, r, unknown);
        bool got_unknown = false;
        const char * got = ggml_inkling_switch_value(GGML_INKLING_SWITCH_FA_PORT, r.text, &got_unknown);
        CHECK(same_text(got, want), "GGML_OPENCL_FA_PORT %s value: want %s, got %s",
              shown(r.text), shown(want), shown(got));
        CHECK(got_unknown == unknown, "GGML_OPENCL_FA_PORT %s unknown: want %d, got %d",
              shown(r.text), (int) unknown, (int) got_unknown);
        const int w = port_expected(want);
        const int on = fa_port_switch(got);
        CHECK(on == w, "GGML_OPENCL_FA_PORT %s fa_port_switch: want %d, got %d", shown(r.text), w, on);
    }
}

static void check_fa_port_split() {
    for (int i = 0; i < N_TEXTS; i++) {
        const tx_row & r = TEXTS[i];
        bool unknown = false;
        const char * want = want_value(GGML_INKLING_SWITCH_FA_PORT_SPLIT, r, unknown);
        bool got_unknown = false;
        const char * got = ggml_inkling_switch_value(GGML_INKLING_SWITCH_FA_PORT_SPLIT, r.text, &got_unknown);
        CHECK(same_text(got, want), "GGML_OPENCL_FA_PORT_SPLIT %s value: want %s, got %s",
              shown(r.text), shown(want), shown(got));
        CHECK(got_unknown == unknown, "GGML_OPENCL_FA_PORT_SPLIT %s unknown: want %d, got %d",
              shown(r.text), (int) unknown, (int) got_unknown);
        const int w = port_expected(want);
        const int on = fa_port_split_switch(got, 0);
        CHECK(on == w, "GGML_OPENCL_FA_PORT_SPLIT %s fa_port_split_switch: want %d, got %d", shown(r.text), w, on);
    }
}

// the tests' FORCE knob is not one of the four switches: greater than 0 it turns the split on
// whatever the switch's text, and it keeps its own parse.
struct force_row { const char * text; int force; int want; };
static const force_row FORCE[] = {
    { nullptr,  3, 1 },
    { "0",      1, 1 },
    { "off",    4, 1 },
    { "0",     -1, 0 },
    { "no",     2, 1 },
    { "bogus",  0, 1 },   // no value: the unset behaviour, which is on
    { "false",  0, 0 },
};

static void check_force() {
    for (const force_row & r : FORCE) {
        const int on = fa_port_split_switch(ggml_inkling_switch_value(GGML_INKLING_SWITCH_FA_PORT_SPLIT, r.text, nullptr), r.force);
        CHECK(on == r.want, "GGML_OPENCL_FA_PORT_SPLIT %s force %d fa_port_split_switch: want %d, got %d",
              shown(r.text), r.force, r.want, on);
    }
}

static void check_names() {
    const struct { ggml_inkling_switch sw; const char * name; } NAMES[] = {
        { GGML_INKLING_SWITCH_DEPTH_MIX,     "GGML_OPENCL_DEPTH_MIX"     },
        { GGML_INKLING_SWITCH_LOOP_CONTROL,  "GGML_OPENCL_LOOP_CONTROL"  },
        { GGML_INKLING_SWITCH_FA_PORT,       "GGML_OPENCL_FA_PORT"       },
        { GGML_INKLING_SWITCH_FA_PORT_SPLIT, "GGML_OPENCL_FA_PORT_SPLIT" },
    };
    for (const auto & n : NAMES) {
        const char * got = ggml_inkling_switch_name(n.sw);
        CHECK(got != nullptr && strcmp(got, n.name) == 0, "ggml_inkling_switch_name(%d): want %s, got %s",
              (int) n.sw, n.name, shown(got));
    }
}

int main() {
    check_depth_mix();
    check_loop_control();
    check_fa_port();
    check_fa_port_split();
    check_force();
    check_names();
    std::printf("inkling switch parse: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0 ? 1 : 0;
}