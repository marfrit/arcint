#pragma once

#include <string>
#include <string_view>
#include <vector>

// The lever check mode (TQ #302): the resolved setting of every tracked lever
// at this start, with the door that set it. Read-only by construction: nothing
// here writes an environment variable, a default or a config; the report names
// what the engine resolves, it does not choose it.
//
// Two doors deliver the report, one renderer:
//
//   --check-levers         the report on stdout, then exit (no model, no card,
//                          no engine: it reads the environment and the registry);
//   ARCINT_CHECK_LEVERS=1  the same lines in the boot log, before the backend,
//                          and the start goes on.
//
// The tracked set is the lever cell's: every pin of
// tests/python/test_lever_defaults.py (the audited set and the frozen shipped
// values, held by that cell against the applied tree's own defaults), plus
// arcint's own default-on serving knobs. The device-free cell
// tests/python/test_lever_check_mode.py holds this registry's values against
// those pins in both directions, so a registry default that drifts from the
// pinned shipped default is red before it can ship - and the registry changes
// no default anywhere: the column is what the engine already ships.
namespace lgc::levers {

// Where a lever is read. The report names it; the value's meaning is the
// engine's, never this module's.
enum class Kind {
    Table,      // the applied tree's shared lever table (ggml_cl_lever_default)
    Parse,      // its own getenv parse at its site (the prefill levers, the flat mc)
    Threshold,  // a measured number, not an on/off (the concat threshold)
    Arcint,     // arcint's own serving knob (src/'s default-on levers)
};

std::string_view kind_name(Kind kind);

struct Lever {
    const char* name;       // the environment variable that carries it
    int         shipped;    // the shipped default: what the engine resolves with the variable unset
    Kind        kind;
    // The CLI flag that would carry this knob, or nullptr: no tracked lever has
    // a CLI door today. A decision that gives one names its flag here, and the
    // resolver reports `cli` for a start that gave it (the python cell holds
    // the empty column until then).
    const char* cli_flag = nullptr;
};

// The tracked levers, in the report's order: the audited set first (off unless
// a proof is on record), then the frozen shipped values, then arcint's own
// default-on serving knobs.
const std::vector<Lever>& registry();

// Where a resolved value came from: the shipped default, the environment, or a
// CLI flag (none of the tracked levers carries one today).
enum class Source { Default, Env, Cli };

std::string_view source_name(Source source);

struct Resolution {
    std::string_view name;
    int              value;     // the effective value (the environment's text read as the engine reads it: atoi)
    Source           source;
    std::string      env_text;  // the raw environment text when source == Env, empty otherwise
};

// Resolve one lever. The doors in order: a CLI flag (only when the knob carries
// one and the flag was given - `cli_value` non-null), then the environment,
// then the shipped default. The environment's text is read as the engine reads
// it (atoi): an empty or non-numeric text is 0, which is what the engine
// resolves through the same door.
Resolution resolve(const Lever& lever, const int* cli_value = nullptr);

// Every lever resolved, in registry order.
std::vector<Resolution> resolve_all();

// The report: header lines, the column header, one line per lever, a summary.
// One entry per line, no trailing newline. --check-levers prints them to
// stdout; ARCINT_CHECK_LEVERS=1 logs them at boot (one log line each).
std::vector<std::string> report_lines();

std::string report_text();

}  // namespace lgc::levers