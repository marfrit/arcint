// The lever check mode's resolver and report (src/util/lever_report.cpp, TQ #302).
//
// This cell is the resolver's: the default state resolves to the shipped default
// with source `default`, an environment value is resolved as the engine reads it
// (atoi, the same door) and reported with source `env` and its raw text, and a
// CLI door - which no tracked lever carries today - is reported as `cli` when
// the knob has one and the flag was given. The registry's values against the
// lever cell's pins (tests/python/test_lever_defaults.py) and the binary's
// output are tests/python/test_lever_check_mode.py's job.
//
// Every case runs against the environment it restores: a lever's name is never
// left set by a cell (the EnvGuard below), because the resolver reads it live.
#include "harness.h"
#include "util/lever_report.h"

#include <cstdlib>
#include <cstring>
#include <cctype>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace lgc::levers;

namespace {

// The environment as it was, restored when the guard dies: setenv/unsetenv
// around the registry's names plus the check mode's own.
struct EnvGuard {
    std::vector<std::pair<std::string, std::optional<std::string>>> saved;

    void capture(const char* name) {
        const char* e = std::getenv(name);
        saved.emplace_back(name, e != nullptr ? std::optional<std::string>{e} : std::nullopt);
    }
    void restore() {
        for (const auto& [name, value] : saved) {
            if (value) ::setenv(name.c_str(), value->c_str(), 1);
            else ::unsetenv(name.c_str());
        }
    }
    ~EnvGuard() { restore(); }

    EnvGuard() = default;
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
    EnvGuard(EnvGuard&& other) noexcept : saved(std::move(other.saved)) { other.saved.clear(); }
    EnvGuard& operator=(EnvGuard&& other) noexcept {
        saved = std::move(other.saved);
        other.saved.clear();
        return *this;
    }
};

// Snapshot every tracked lever's name (plus the check mode's own), then unset
// them all: the default state a report starts from.
EnvGuard clean_environment() {
    EnvGuard guard;
    for (const Lever& lever : registry()) guard.capture(lever.name);
    guard.capture("ARCINT_CHECK_LEVERS");
    for (const auto& [name, _] : guard.saved) ::unsetenv(name.c_str());
    return guard;
}

bool is_env_name(const std::string& name) {
    if (name.empty()) return false;
    if (!(std::isupper(static_cast<unsigned char>(name[0])) || name[0] == '_')) return false;
    for (char c : name) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
    }
    return true;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t nl = text.find('\n', at);
        out.push_back(text.substr(at, nl == std::string::npos ? std::string::npos : nl - at));
        if (nl == std::string::npos) break;
        at = nl + 1;
    }
    return out;
}

// The report's lever lines as name -> line: a line at column 2 whose third
// token is a reads name (table/parse/threshold/arcint). The column header's
// first token is `lever`, which is no lever's name, and the reads token is what
// tells a lever line from any other indented line; a name is matched whole as
// the token (MV_Q8_R5G is a prefix of MV_Q8_R5G_NR, and the token is the whole
// word).
std::map<std::string, std::string> lever_lines_of(const std::string& text) {
    std::map<std::string, std::string> out;
    for (const std::string& line : lines_of(text)) {
        if (line.rfind("  ", 0) != 0) continue;
        std::vector<std::string> toks;
        size_t at = 2;
        while (at < line.size()) {
            const size_t sp = line.find(' ', at);
            if (sp == std::string::npos) {
                toks.push_back(line.substr(at));
                break;
            }
            if (sp > at) toks.push_back(line.substr(at, sp - at));   // the column padding is no token
            at = sp + 1;
        }
        if (toks.size() < 4) continue;
        const std::string& reads = toks[2];
        if (reads != "table" && reads != "parse" && reads != "threshold" && reads != "arcint") continue;
        out.emplace(toks[0], line);
    }
    return out;
}

}  // namespace

TEST(lever_report_registry_shape) {
    std::set<std::string> seen;
    for (const Lever& lever : registry()) {
        CHECK(lever.name != nullptr);
        CHECK(is_env_name(lever.name));
        CHECK(seen.insert(lever.name).second);          // one row a lever: a duplicate is two answers
        CHECK(lever.shipped >= 0);
        // No tracked lever carries a CLI door today; a decision that gives one
        // names it in the registry and in tests/python/test_lever_check_mode.py.
        CHECK(lever.cli_flag == nullptr);
        const std::string kind(kind_name(lever.kind));
        CHECK(kind == "table" || kind == "parse" || kind == "threshold" || kind == "arcint");
        if (std::strncmp(lever.name, "ARCINT_", 7) == 0) {
            // arcint's own knobs are the default-on serving levers: the report's
            // ARCINT half ships them on (=0 the kill switch).
            CHECK_EQ(lever.shipped, 1);
        }
    }
    CHECK(seen.size() >= 40);   // the lever cell's 42 pins plus arcint's four
}

TEST(lever_report_default_state) {
    EnvGuard env = clean_environment();
    for (const Lever& lever : registry()) {
        const Resolution r = resolve(lever);
        CHECK_EQ(std::string(r.name), std::string(lever.name));
        CHECK_EQ(r.value, lever.shipped);
        CHECK(r.source == Source::Default);
        CHECK(r.env_text.empty());
    }
}

TEST(lever_report_env_door) {
    EnvGuard env = clean_environment();
    for (const Lever& lever : registry()) {
        // The kill switch: =0 resolves 0 through the environment's door.
        CHECK(::setenv(lever.name, "0", 1) == 0);
        Resolution r = resolve(lever);
        CHECK_EQ(r.value, 0);
        CHECK(r.source == Source::Env);
        CHECK_EQ(r.env_text, std::string("0"));
        // A value the engine's atoi reads as a number (a mode, a mask, a count).
        CHECK(::setenv(lever.name, "3", 1) == 0);
        r = resolve(lever);
        CHECK_EQ(r.value, 3);
        CHECK(r.source == Source::Env);
        CHECK_EQ(r.env_text, std::string("3"));
        // The engine's door is getenv != nullptr: an empty text is a value the
        // environment set, and atoi reads it 0 - the report says what the engine
        // resolves, not what the text looked like.
        CHECK(::setenv(lever.name, "", 1) == 0);
        r = resolve(lever);
        CHECK_EQ(r.value, 0);
        CHECK(r.source == Source::Env);
        CHECK_EQ(r.env_text, std::string(""));
        ::unsetenv(lever.name);
        r = resolve(lever);
        CHECK_EQ(r.value, lever.shipped);
        CHECK(r.source == Source::Default);
    }
}

TEST(lever_report_cli_door) {
    EnvGuard env = clean_environment();
    // A knob with a CLI door (no tracked lever carries one today; the resolver
    // reports the door when a decision adds it).
    const Lever flagged{"ARCINT_TEST_LEVER", 1, Kind::Arcint, "--test-lever"};
    // No flag given: the environment's door, then the shipped default.
    Resolution r = resolve(flagged);
    CHECK_EQ(r.value, 1);
    CHECK(r.source == Source::Default);
    CHECK(::setenv("ARCINT_TEST_LEVER", "2", 1) == 0);
    r = resolve(flagged);
    CHECK_EQ(r.value, 2);
    CHECK(r.source == Source::Env);
    // The flag given: the CLI's value, with its source named.
    const int given = 5;
    r = resolve(flagged, &given);
    CHECK_EQ(r.value, 5);
    CHECK(r.source == Source::Cli);
    CHECK(r.env_text.empty());
    ::unsetenv("ARCINT_TEST_LEVER");
    // A knob without a door never reports `cli`, whatever the caller hands it.
    r = resolve(registry()[0], &given);
    CHECK(r.source != Source::Cli);
    CHECK_EQ(r.value, registry()[0].shipped);
}

TEST(lever_report_text) {
    EnvGuard env = clean_environment();
    const std::string text = report_text();
    const std::map<std::string, std::string> by_name = lever_lines_of(text);
    CHECK_EQ(by_name.size(), registry().size());
    for (const Lever& lever : registry()) {
        const auto it = by_name.find(lever.name);
        CHECK(it != by_name.end());
        if (it == by_name.end()) continue;
        CHECK(it->second.find("default") != std::string::npos);
    }
    CHECK(text.find("changes no lever default") != std::string::npos);
    CHECK(text.find("tracked levers:") != std::string::npos);
    // An environment value shows its door and its raw text; the rest keeps its default.
    CHECK(::setenv("GGML_OPENCL_TOPK_NIB", "0", 1) == 0);
    CHECK(::setenv("ARCINT_GREEDY_DEVICE", "0", 1) == 0);
    const std::string mutated = report_text();
    const std::map<std::string, std::string> by_name2 = lever_lines_of(mutated);
    CHECK_EQ(by_name2.size(), registry().size());
    CHECK(by_name2.at("GGML_OPENCL_TOPK_NIB").find("env 0") != std::string::npos);
    CHECK(by_name2.at("GGML_OPENCL_TOPK_NIB").find("off") != std::string::npos);
    CHECK(by_name2.at("ARCINT_GREEDY_DEVICE").find("env 0") != std::string::npos);
    CHECK(by_name2.at("ARCINT_LOGITS_INPLACE").find("default") != std::string::npos);
    CHECK(mutated.find("from the environment: 2") != std::string::npos);
}