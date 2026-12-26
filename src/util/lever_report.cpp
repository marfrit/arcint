#include "util/lever_report.h"

#include <cstdio>
#include <cstdlib>

namespace lgc::levers {

std::string_view kind_name(Kind kind) {
    switch (kind) {
        case Kind::Table:     return "table";
        case Kind::Parse:     return "parse";
        case Kind::Threshold: return "threshold";
        case Kind::Arcint:    return "arcint";
    }
    return "?";
}

std::string_view source_name(Source source) {
    switch (source) {
        case Source::Default: return "default";
        case Source::Env:     return "env";
        case Source::Cli:     return "cli";
    }
    return "?";
}

// The tracked levers. The GGML_OPENCL_* rows are the pins of
// tests/python/test_lever_defaults.py (AUDITED, then FROZEN_SHIPPED, in that
// file's order); the ARCINT_* rows are arcint's own default-on serving knobs,
// pinned at their parse sites by tests/python/test_lever_check_mode.py. These
// values are the shipped defaults the engine already resolves - the report
// names them, it does not set them; the cells hold them against the applied
// tree and the parse sites, so a drift is red before it can ship.
const std::vector<Lever>& registry() {
    static const std::vector<Lever> levers = {
        // --- the audited set: off unless a proof is on record (the lever cell's AUDITED) ---
        {"GGML_OPENCL_FUSE_QK_NORM_ROPE", 0, Kind::Table},
        {"GGML_OPENCL_GDN_RS_INTEL",      0, Kind::Parse},
        {"GGML_OPENCL_MV_Q8_ROWSPLIT_MC", 0, Kind::Parse},
        {"GGML_OPENCL_CVT_FUSE",          7, Kind::Parse},   // proven on 2026-12-21; =0 is the kill switch
        {"GGML_OPENCL_F32MM_BM",          1, Kind::Parse},   // proven on 2026-12-21; =0 is the kill switch
        {"GGML_OPENCL_F32MM_GATE1",       1, Kind::Parse},   // proven on 2026-12-21; =0 is the kill switch
        {"GGML_OPENCL_HC_NORM_ROW",       1, Kind::Parse},   // proven on 2026-12-21; =0 is the kill switch
        {"GGML_OPENCL_MV_Q8_FLAT_MC",     0, Kind::Parse},   // a number, not an on/off: 0..8, opt-in
        // --- the nine G1 decode levers: on as a set (the operator's 19.12.2026 head decision,
        // the modes the audit ruling of 20.12.2026 pinned); =0 is each one's kill switch ---
        {"GGML_OPENCL_TOPK_NIB",         2, Kind::Table},
        {"GGML_OPENCL_PICK_WIDE",        1, Kind::Table},
        {"GGML_OPENCL_IDX_PAD_SG",       1, Kind::Table},
        {"GGML_OPENCL_KQ_GU_SPLIT",      1, Kind::Table},
        {"GGML_OPENCL_KQ_RED_SPLIT",     1, Kind::Table},
        {"GGML_OPENCL_KQ_RED_TAIL1",     2, Kind::Table},
        {"GGML_OPENCL_ROUTER_RED1",      1, Kind::Table},
        {"GGML_OPENCL_ROUTER_TAIL1",     2, Kind::Table},
        {"GGML_OPENCL_SHEXP_GATE_RED1",  1, Kind::Table},
        // --- the rest of the lever table's shipped values (the lever cell's FROZEN_SHIPPED) ---
        {"GGML_OPENCL_CONCAT_SMALL_MAX", 16384, Kind::Threshold},   // the measured threshold, not an on/off
        {"GGML_OPENCL_FUSE_SHEXP2",      2, Kind::Table},
        {"GGML_OPENCL_MV_Q8_R5G",        11, Kind::Table},
        {"GGML_OPENCL_MV_Q8_R5G_NR",     2, Kind::Table},
        {"GGML_OPENCL_FUSE_GDN_CONV",    2, Kind::Table},
        {"GGML_OPENCL_FA_SPLIT_GQA",     1, Kind::Table},
        {"GGML_OPENCL_FA_MERGE_PIPE",    1, Kind::Table},
        {"GGML_OPENCL_FA_LIST",          1, Kind::Table},
        {"GGML_OPENCL_TOPK_SLM",         1, Kind::Table},
        {"GGML_OPENCL_FUSE_IDX_Q8",      1, Kind::Table},
        {"GGML_OPENCL_FUSE_FWHT_SET_ROWS", 1, Kind::Table},
        {"GGML_OPENCL_FUSE_IDX_PAD",     1, Kind::Table},
        {"GGML_OPENCL_FUSE_IDX_POOL",    1, Kind::Table},
        {"GGML_OPENCL_FUSE_IDX_NORM_ROPE", 1, Kind::Table},
        {"GGML_OPENCL_FUSE_FWHT_GATE",   1, Kind::Table},
        {"GGML_OPENCL_FWHT_SG",          1, Kind::Table},
        {"GGML_OPENCL_FUSE_MOE_DOWN_RED", 1, Kind::Table},
        {"GGML_OPENCL_FUSE_TOPK_QUANT",  1, Kind::Table},
        {"GGML_OPENCL_FUSE_ROUTER_TOPK", 1, Kind::Table},
        {"GGML_OPENCL_FUSE_MOE_GU_IQ",   1, Kind::Table},
        {"GGML_OPENCL_KQ_RL",            1, Kind::Table},
        {"GGML_OPENCL_GDN_GRF128",       1, Kind::Table},
        {"GGML_OPENCL_FUSE_GDN_CPY1",    1, Kind::Table},
        {"GGML_OPENCL_FUSE_GDN_OUT",     1, Kind::Table},
        {"GGML_OPENCL_TOPK_SCAN",        1, Kind::Table},
        // --- arcint's own default-on serving knobs (=0 turns each one off) ---
        {"ARCINT_GREEDY_DEVICE",     1, Kind::Arcint},
        {"ARCINT_LOGITS_INPLACE",    1, Kind::Arcint},
        {"ARCINT_DFLASH_FEAT_DEV",   1, Kind::Arcint},
        {"ARCINT_ARGMAX_SIMD",       1, Kind::Arcint},
    };
    return levers;
}

Resolution resolve(const Lever& lever, const int* cli_value) {
    if (lever.cli_flag != nullptr && cli_value != nullptr) {
        return Resolution{lever.name, *cli_value, Source::Cli, std::string{}};
    }
    const char* e = std::getenv(lever.name);
    if (e != nullptr) {
        return Resolution{lever.name, std::atoi(e), Source::Env, std::string{e}};
    }
    return Resolution{lever.name, lever.shipped, Source::Default, std::string{}};
}

std::vector<Resolution> resolve_all() {
    std::vector<Resolution> out;
    out.reserve(registry().size());
    for (const Lever& lever : registry()) out.push_back(resolve(lever));
    return out;
}

namespace {

// The setting column: on, off, or the number the lever resolves (a mode such as
// TOPK_NIB's 2, a mask such as CVT_FUSE's 7, a row count such as MV_Q8_R5G's
// 11). The threshold is its number: it is not an on/off.
std::string setting_text(const Lever& lever, int value) {
    if (lever.kind == Kind::Threshold) return std::to_string(value);
    if (value == 0) return "off";
    if (value == 1) return "on";
    return std::to_string(value);
}

std::string lever_line(const Lever& lever, const Resolution& r) {
    char line[256];
    std::snprintf(line, sizeof(line), "  %-34s%-8s%-11s", lever.name,
                  setting_text(lever, r.value).c_str(), std::string(kind_name(lever.kind)).c_str());
    std::string out = line;
    switch (r.source) {
        case Source::Default:
            out += "default";
            break;
        case Source::Cli:
            out += "cli ";
            out += std::to_string(r.value);
            break;
        case Source::Env:
            out += "env ";
            out += r.env_text;   // the raw text, as the engine's door reads it
            break;
    }
    return out;
}

}  // namespace

std::vector<std::string> report_lines() {
    const std::vector<Lever>& levers = registry();
    const std::vector<Resolution> rs = resolve_all();
    std::vector<std::string> out;
    out.push_back("arcint lever check: every tracked lever's resolved setting at this start.");
    out.push_back("Read-only: the report changes no lever default. Source is the door that set");
    out.push_back("the value - default, env (the raw text) or cli; no tracked lever carries a");
    out.push_back("CLI flag today. Setting: on | off | the number the lever resolves.");
    out.push_back("");
    out.push_back("  lever                               setting  reads       source");
    size_t on = 0, off = 0, threshold = 0, from_env = 0, from_cli = 0, from_default = 0;
    for (size_t i = 0; i < levers.size(); ++i) {
        const Resolution& r = rs[i];
        out.push_back(lever_line(levers[i], r));
        if (levers[i].kind == Kind::Threshold) {
            ++threshold;
        } else if (r.value != 0) {
            ++on;
        } else {
            ++off;
        }
        switch (r.source) {
            case Source::Default: ++from_default; break;
            case Source::Env:     ++from_env;     break;
            case Source::Cli:     ++from_cli;     break;
        }
    }
    out.push_back("");
    char summary[256];
    std::snprintf(summary, sizeof(summary),
                  "%zu tracked levers: %zu on, %zu off, %zu at their threshold number; from the "
                  "default: %zu, from the environment: %zu, from the CLI: %zu",
                  rs.size(), on, off, threshold, from_default, from_env, from_cli);
    out.push_back(summary);
    return out;
}

std::string report_text() {
    const std::vector<std::string> lines = report_lines();
    std::string out;
    for (const std::string& line : lines) {
        out += line;
        out += "\n";
    }
    return out;
}

}  // namespace lgc::levers