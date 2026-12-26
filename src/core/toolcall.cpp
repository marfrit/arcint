#include "core/toolcall.h"

#include <algorithm>
#include <charconv>
#include <initializer_list>
#include <limits>
#include <system_error>

#include <nlohmann/json.hpp>

#include "core/chat.h"
#include "core/markers.h"
#include "util/log.h"
#include "util/text.h"

namespace lgc {
constexpr std::string_view kOpen      = "<tool_call>";
constexpr std::string_view kClose     = "</tool_call>";
constexpr std::string_view kFnOpen    = "<function=";
constexpr std::string_view kFnClose   = "</function>";
constexpr std::string_view kParamOpen = "<parameter=";
constexpr std::string_view kParamEnd  = "</parameter>";
namespace {

using json = nlohmann::json;

// The coder template wraps every value in newlines. Strip exactly one on each
// side — a value that legitimately starts with a blank line keeps it.
std::string_view strip_one_newline(std::string_view v) {
    if (!v.empty() && v.front() == '\n') v.remove_prefix(1);
    if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
    return v;
}

json coerce(std::string_view raw, const std::string& type) {
    const std::string s(raw);

    if (type == "string" || type.empty()) return s;

    if (type == "integer" || type == "number") {
        try {
            json parsed = json::parse(s);
            if (parsed.is_number()) return parsed;
        } catch (const json::exception&) {
        }
        return s;
    }
    if (type == "boolean") {
        const std::string_view t = text::trim(s);
        if (text::iequals(t, "true")) return true;
        if (text::iequals(t, "false")) return false;
        return s;
    }
    if (type == "object" || type == "array") {
        try {
            json parsed = json::parse(s);
            if ((type == "object" && parsed.is_object()) ||
                (type == "array" && parsed.is_array())) {
                return parsed;
            }
        } catch (const json::exception&) {
        }
        return s;
    }
    return s;
}

// <function=NAME> ... </function> with <parameter=KEY>VALUE</parameter> inside.
bool parse_xml_body(std::string_view body, const ToolSchemas* schemas, ToolCall& out) {
    const size_t fn = body.find(kFnOpen);
    if (fn == std::string_view::npos) return false;

    const size_t name_start = fn + kFnOpen.size();
    const size_t name_end   = body.find('>', name_start);
    if (name_end == std::string_view::npos) return false;

    out.name = std::string(text::trim(body.substr(name_start, name_end - name_start)));
    if (out.name.empty()) return false;

    size_t body_end = body.find(kFnClose, name_end);
    if (body_end == std::string_view::npos) body_end = body.size();

    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }

    json args = json::object();
    size_t cursor = name_end + 1;
    while (cursor < body_end) {
        const size_t p = body.find(kParamOpen, cursor);
        if (p == std::string_view::npos || p >= body_end) break;

        const size_t key_start = p + kParamOpen.size();
        const size_t key_end   = body.find('>', key_start);
        if (key_end == std::string_view::npos || key_end >= body_end) break;

        const std::string key(text::trim(body.substr(key_start, key_end - key_start)));

        const size_t val_start = key_end + 1;
        size_t       val_end   = body.find(kParamEnd, val_start);
        bool         closed    = val_end != std::string_view::npos && val_end <= body_end;
        if (!closed) val_end = body_end;

        const std::string_view raw =
            strip_one_newline(body.substr(val_start, val_end - val_start));

        std::string type;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) type = it->second;
        }
        if (!key.empty()) args[key] = coerce(raw, type);

        cursor = closed ? val_end + kParamEnd.size() : body_end;
    }

    out.arguments = args.dump();
    return true;
}

// {"name": "f", "arguments": {...}} — `arguments` may also arrive as a string.
bool parse_json_body(std::string_view body, ToolCall& out) {
    json parsed;
    try {
        parsed = json::parse(body);
    } catch (const json::exception&) {
        return false;
    }
    if (!parsed.is_object()) return false;

    if (parsed.contains("name") && parsed["name"].is_string()) {
        out.name = parsed["name"].get<std::string>();
    } else {
        return false;
    }

    if (parsed.contains("arguments")) {
        const json& a = parsed["arguments"];
        out.arguments = a.is_string() ? a.get<std::string>() : a.dump();
    } else {
        out.arguments = "{}";
    }
    return true;
}

// ---- Gemma 4's call form ---------------------------------------------------
//   <open>call:NAME{key:<str>value<str>,n:1,o:{a:true},l:[1,2]}<close>
// A recursive-descent reader over the text between the markers.

constexpr int kMaxDepth = 32;

struct Cursor {
    std::string_view s;
    size_t           i = 0;
    bool done() const { return i >= s.size(); }
    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
    }
    bool eat(std::string_view tok) {
        if (s.substr(i, tok.size()) != tok) return false;
        i += tok.size();
        return true;
    }
};

bool read_value(Cursor& c, json& out, int depth, const std::string* type_hint);

// A bare literal: runs to the next separator at this level.
json bare_value(std::string_view tok, const std::string* type_hint) {
    tok = text::trim(tok);
    const std::string raw(tok);
    // a value in ordinary quotes is the JSON string it spells, quotes off
    if (!tok.empty() && tok.front() == '"') {
        try {
            json parsed = json::parse(raw);
            if (parsed.is_string()) return parsed.get<std::string>();
        } catch (const json::exception&) {
        }
    }
    if (type_hint != nullptr && *type_hint == "string") return raw;
    if (tok == "true") return true;
    if (tok == "false") return false;
    if (tok == "null") return nullptr;
    try {
        json parsed = json::parse(raw);
        if (parsed.is_number()) return parsed;
    } catch (const json::exception&) {
    }
    return raw;
}

bool read_key(Cursor& c, std::string& key) {
    c.skip_ws();
    if (c.eat(markers::kGemmaStrDelim)) {
        const size_t end = c.s.find(markers::kGemmaStrDelim, c.i);
        if (end == std::string_view::npos) return false;
        key = std::string(c.s.substr(c.i, end - c.i));
        c.i = end + markers::kGemmaStrDelim.size();
        c.skip_ws();
        return c.eat(":") && !key.empty();
    }
    const size_t colon = c.s.find(':', c.i);
    if (colon == std::string_view::npos) return false;
    key = std::string(text::trim(c.s.substr(c.i, colon - c.i)));
    c.i = colon + 1;
    return !key.empty() && key.find_first_of("{}[],") == std::string::npos;
}

bool read_object(Cursor& c, json& out, int depth, const ParamTypes* types) {
    if (depth > kMaxDepth || !c.eat("{")) return false;
    out = json::object();
    c.skip_ws();
    if (c.eat("}")) return true;
    for (;;) {
        std::string key;
        if (!read_key(c, key)) return false;
        const std::string* hint = nullptr;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) hint = &it->second;
        }
        json v;
        if (!read_value(c, v, depth + 1, hint)) return false;
        out[key] = std::move(v);
        c.skip_ws();
        if (c.eat(",")) continue;
        return c.eat("}");
    }
}

bool read_array(Cursor& c, json& out, int depth) {
    if (depth > kMaxDepth || !c.eat("[")) return false;
    out = json::array();
    c.skip_ws();
    if (c.eat("]")) return true;
    for (;;) {
        json v;
        if (!read_value(c, v, depth + 1, nullptr)) return false;
        out.push_back(std::move(v));
        c.skip_ws();
        if (c.eat(",")) continue;
        return c.eat("]");
    }
}

bool read_value(Cursor& c, json& out, int depth, const std::string* type_hint) {
    c.skip_ws();
    if (c.done()) return false;
    if (c.eat(markers::kGemmaStrDelim)) {
        const size_t end = c.s.find(markers::kGemmaStrDelim, c.i);
        if (end == std::string_view::npos) return false;
        // the same coercion as the Qwen form: a delimited string for a declared
        // integer, number, boolean, object or array is read as that type
        out = coerce(c.s.substr(c.i, end - c.i), type_hint != nullptr ? *type_hint : std::string());
        c.i = end + markers::kGemmaStrDelim.size();
        return true;
    }
    if (c.s[c.i] == '{') return read_object(c, out, depth, nullptr);
    if (c.s[c.i] == '[') return read_array(c, out, depth);
    const size_t start = c.i;
    while (c.i < c.s.size() && c.s[c.i] != ',' && c.s[c.i] != '}' && c.s[c.i] != ']') ++c.i;
    if (c.i == start) return false;
    out = bare_value(c.s.substr(start, c.i - start), type_hint);
    return true;
}

// ---- --tool-call-cut: the block that runs to the end of the turn -----------
// (DESIGN.md §3.7, core/toolcall.h ParseEnd). Every builder below turns the raw
// tail of such a block into one call, its arguments the bytes the model had
// generated: the JSON form keeps them as they are, the XML and Gemma forms
// synthesize a JSON prefix in generation order. A builder returns false when
// the block has no complete function name yet: that block is content, as with
// ParseEnd::text.

std::string_view rtrim_ws(std::string_view s) {
    while (!s.empty()) {
        const char c = s.back();
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') s.remove_suffix(1);
        else break;
    }
    return s;
}

// The text without a codepoint the cut split (a lead byte whose continuation
// bytes ran off the end of the turn).
std::string_view rtrim_partial_codepoint(std::string_view s) {
    size_t back = 0;
    while (back < s.size() && back < 4) {
        const unsigned char b = static_cast<unsigned char>(s[s.size() - 1 - back]);
        if ((b & 0xC0) == 0x80) {   // continuation byte: still inside the codepoint
            ++back;
            continue;
        }
        size_t need = 1;
        if ((b & 0xE0) == 0xC0) need = 2;
        else if ((b & 0xF0) == 0xE0) need = 3;
        else if ((b & 0xF8) == 0xF0) need = 4;
        if (need > back + 1) s.remove_suffix(back + 1);
        break;
    }
    return s;
}

// Bytes at the end of `s` that are the start of `marker` (a codepoint the cut
// split is dropped too). The closed parsers find their block by the exact
// closer; the cut tail can hold any non-empty prefix of it and still mean a
// block that ended at the turn. No proper prefix of a closer is also a prefix
// of its opener (checked for every pair here: both spellings of the Qwen
// closer and the Gemma opener), so those bytes belong to no other construct.
size_t partial_marker_len(std::string_view s, std::string_view marker) {
    s = rtrim_partial_codepoint(s);
    for (size_t len = marker.size() - 1; len >= 1; --len) {
        if (len <= s.size() && s.compare(s.size() - len, len, marker, 0, len) == 0) return len;
    }
    return 0;
}

// The same for a run that may end on the start of any of several markers: the
// longest tail of `s` that is a proper prefix of one of them.
size_t partial_marker_len_any(std::string_view s, std::initializer_list<std::string_view> markers) {
    size_t best = 0;
    for (const std::string_view m : markers) best = std::max(best, partial_marker_len(s, m));
    return best;
}

// A run of a cut block's XML body that is markup-free: what the model wrote
// after a function name it had already completed, instead of parameters. It is
// the turn's text and goes to the content; it is never an argument. A partial
// marker at its end is markup being generated and is dropped, one newline at
// either edge is the block's own formatting (as in a parameter's value), and a
// run that is only whitespace is the block's layout, not prose.
void append_block_prose(std::string& prose, std::string_view gap) {
    gap = gap.substr(0, gap.size() - partial_marker_len_any(gap, {kParamOpen, kParamEnd, kFnClose}));
    const std::string_view body = strip_one_newline(gap);
    bool                   blank = true;
    for (const char c : body) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') { blank = false; break; }
    }
    if (blank) return;
    prose.append(body);
}

// A string value the cut took mid-way: JSON-escaped, without the closing
// quote. Quotes and backslashes escape, control bytes keep JSON's names, the
// rest of the text (UTF-8 included) goes out as it was written.
void append_partial_json_string(std::string& out, std::string_view raw) {
    out += '"';
    for (const char ch : raw) {
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if (static_cast<unsigned char>(ch) < 0x20) {
            switch (ch) {
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default: break;   // any other control byte has no JSON prefix
            }
        } else out += ch;
    }
}

// i at a `"`; on true it sits right after the closing quote.
bool read_json_string(std::string_view s, size_t& i, std::string& val) {
    if (i >= s.size() || s[i] != '"') return false;
    size_t p = i + 1;
    std::string acc;
    while (p < s.size()) {
        if (s[p] == '\\') { if (p + 1 >= s.size()) return false; acc.push_back(s[p]); acc.push_back(s[p + 1]); p += 2; continue; }
        if (s[p] == '"') { val = acc; i = p + 1; return true; }
        acc.push_back(s[p++]);
    }
    return false;   // the string itself is still being generated
}

// i at a `"key"` plus its `:`; on true i sits after the colon. A cut before
// either is no complete key.
bool read_closed_key(std::string_view s, size_t& i, std::string& key) {
    size_t p = i;
    std::string raw;
    if (!read_json_string(s, p, raw)) return false;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    if (p >= s.size() || s[p] != ':') return false;
    try {
        key = json::parse("\"" + raw + "\"").get<std::string>();
    } catch (const json::exception&) {
        key = raw;   // an unterminated escape: the bytes as written
    }
    i = p + 1;
    return true;
}

// i at a JSON value; on true it sits right after the value, on false the
// value ran to the end of the text. Braces and brackets inside strings do
// not count (the inkling parser's scan is the same one).
bool json_value_closed(std::string_view s, size_t& i) {
    if (i >= s.size()) return false;
    int depth = 0;
    bool in_str = false, escaped = false;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') {
            if (--depth == 0) { ++i; return true; }
            if (depth < 0) return false;
        }
    }
    return false;
}

// The Qwen JSON form: {"name": NAME[, "arguments": VALUE]}. The name is
// complete when its string is closed and was the first member; the arguments
// are the value's raw bytes to the cut, trailing whitespace trimmed, and ""
// when the value was not started or not this key's.
bool cut_qwen_json(std::string_view b, ToolCall& out) {
    auto skip_ws = [&b](size_t& i) {
        while (i < b.size() && (b[i] == ' ' || b[i] == '\t' || b[i] == '\r' || b[i] == '\n')) ++i;
    };
    size_t i = 1;   // past the '{'
    skip_ws(i);
    std::string key;
    if (!read_closed_key(b, i, key) || key != "name") return false;
    skip_ws(i);
    std::string raw;
    if (!read_json_string(b, i, raw)) return false;   // the name is still being generated
    try {
        out.name = json::parse("\"" + raw + "\"").get<std::string>();
    } catch (const json::exception&) {
        out.name = raw;
    }
    skip_ws(i);
    out.arguments.clear();
    if (i < b.size() && b[i] == ',') {
        ++i;
        skip_ws(i);
        std::string akey;
        if (read_closed_key(b, i, akey) && akey == "arguments") {
            skip_ws(i);   // read_closed_key left i past the ':'
            const size_t val = i;
            if (!json_value_closed(b, i)) out.arguments = std::string(rtrim_ws(b.substr(val)));
            else {
                out.arguments = std::string(rtrim_ws(b.substr(val, i - val)));
                // the value's own closing brace doubles as the object's
                // when it is the last member; the bytes after it are the
                // block's cut markup either way and never a brace
                if (i < b.size() && b[i] == '}') ++i;
            }
        }
    }
    // a codepoint the split took, left in the raw prefix, is not UTF-8 any
    // more: it never reaches a wire field
    out.arguments = std::string(rtrim_partial_codepoint(out.arguments));
    return true;
}

// The Qwen XML form. Return states: no call, a cut call, and - only at a
// natural stop whose block generated </function> - the complete call, whose
// arguments are exactly the ones the closed block would have had. (The
// wrapper's own closer is never there: the loop's close lookup failed.)
// The outcome of cut_qwen_xml (and of the Qwen block cut in general).
enum CutCall { kNoCall = 0, kCutCall, kWholeCall };

// `prose` receives the body's markup-free runs in generation order (the turn's
// text; see append_block_prose). The arguments are the parameter bytes only.
int cut_qwen_xml(std::string_view body, const ToolSchemas* schemas, ParseEnd end, ToolCall& out,
                 std::string& prose) {
    const size_t fn = body.find(kFnOpen);
    if (fn == std::string_view::npos) return kNoCall;   // no complete name: content
    const size_t name_end = body.find('>', fn + kFnOpen.size());
    if (name_end == std::string_view::npos) return kNoCall;   // the name is still being generated
    out.name = std::string(text::trim(body.substr(fn + kFnOpen.size(), name_end - fn - kFnOpen.size())));
    if (out.name.empty()) return kNoCall;

    // A natural stop whose block generated </function>: the call is complete,
    // its arguments exactly the ones the closed block would have had (only the
    // wrapper's closer is missing, which no model draws at a stop token).
    if (end == ParseEnd::cut_call_stop && body.find(kFnClose) != std::string_view::npos) {
        ToolCall whole;
        whole.id = out.id;
        if (parse_xml_body(body, schemas, whole) && !whole.name.empty()) {
            out.name      = std::move(whole.name);
            out.arguments = std::move(whole.arguments);
            return kWholeCall;
        }
    }

    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }
    std::string_view params = body.substr(name_end + 1);
    const size_t fc = params.find(kFnClose);
    if (fc != std::string_view::npos) params = params.substr(0, fc);   // the brace goes on below
    std::string a = "{";
    bool first = true;
    bool tail_is_prose = true;   // the run after the last parameter read is still the model's text
    size_t cur = 0;
    while (cur < params.size()) {
        const size_t p = params.find(kParamOpen, cur);
        if (p == std::string_view::npos) break;                       // no further parameter
        append_block_prose(prose, params.substr(cur, p - cur));       // what stands between two parameters
        const size_t key_end = params.find('>', p + kParamOpen.size());
        if (key_end == std::string_view::npos) { tail_is_prose = false; break; }   // the key is being generated
        const std::string key(std::string(text::trim(params.substr(p + kParamOpen.size(), key_end - p - kParamOpen.size()))));
        if (key.empty()) { tail_is_prose = false; break; }
        const size_t v = key_end + 1;
        const size_t vend = params.find(kParamEnd, v);
        std::string type;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) type = it->second;   // a declared name without a type is a string
        }
        if (vend == std::string_view::npos) {
            // the value runs to the cut: a string or undeclared parameter is
            // its JSON prefix without the closing quote, every other type's
            // value is omitted
            if (!type.empty() && type != "string") { tail_is_prose = false; break; }
            if (!first) a += ",";
            a += json(key).dump() + ":";
            append_partial_json_string(a, rtrim_partial_codepoint(strip_one_newline(params.substr(v))));
            out.arguments = std::move(a);
            return kCutCall;
        }
        json value = coerce(strip_one_newline(params.substr(v, vend - v)), type);
        if (value.is_discarded()) { tail_is_prose = false; break; }
        if (!first) a += ",";
        a += json(key).dump() + ":" + value.dump();
        first = false;
        cur = vend + kParamEnd.size();
    }
    if (tail_is_prose && cur < params.size()) append_block_prose(prose, params.substr(cur));   // the last run
    if (fc != std::string_view::npos) a += "}";   // the brace only at the function closer
    out.arguments = std::move(a);
    return kCutCall;
}

// The text between the markers: call:NAME{...}
bool parse_gemma_body(std::string_view body, const ToolSchemas* schemas, ToolCall& out) {
    Cursor c{text::trim(body), 0};
    if (!c.eat("call:")) return false;
    const size_t brace = c.s.find('{', c.i);
    if (brace == std::string_view::npos) return false;
    out.name = std::string(text::trim(c.s.substr(c.i, brace - c.i)));
    if (out.name.empty()) return false;
    c.i = brace;
    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }
    json args;
    if (!read_object(c, args, 0, types)) return false;
    c.skip_ws();
    if (!c.done()) return false;   // text after the closing brace: not a call
    out.arguments = args.dump();
    return true;
}

// The Gemma form's cut members, in generation order: a complete pair is
// dumped as the coerced JSON, a cut delimited string of a string or undeclared
// parameter is its prefix without the closing quote, and a cut bare value,
// string, object or array (or a cut string of another type) is omitted. The
// closing brace only when the object closed.
bool cut_gemma_body(std::string_view body, const ToolSchemas* schemas, ToolCall& out) {
    // Qwen's tag spelling also sits in Gemma 4's vocabulary and its byte `<`
    // starts both Gemma markers: when that is where the turn ended there is no
    // telling which block was being closed, and the call counts as not started.
    const size_t p = partial_marker_len(body, kClose);
    if (p == 1 && body.back() == '<') return false;
    body = body.substr(0, body.size() - p);
    Cursor c{text::trim(body), 0};
    if (!c.eat("call:")) return false;
    const size_t brace = c.s.find('{', c.i);
    if (brace == std::string_view::npos || brace == c.i) return false;   // no complete name
    out.name = std::string(text::trim(c.s.substr(c.i, brace - c.i)));
    if (out.name.empty()) return false;
    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }
    c.i = brace + 1;
    std::string a = "{";
    bool first = true;
    for (;;) {
        c.skip_ws();
        if (c.done()) break;
        std::string key;
        if (!read_key(c, key) || key.empty()) break;        // a cut key ends the members
        c.skip_ws();                                        // read_key left i past the ':'
        c.skip_ws();
        if (c.done()) break;                                // the value was not started
        std::string type;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) type = it->second;      // declared without a type: a string
        }
        json v;
        size_t cut_str = std::string_view::npos;            // end of a cut delimited string's bytes
        if (c.eat(markers::kGemmaStrDelim)) {
            const size_t end = c.s.find(markers::kGemmaStrDelim, c.i);
            if (end == std::string_view::npos) {
                if (!type.empty() && type != "string") break;   // only strings keep their prefix
                cut_str = c.i;
            } else {
                v = coerce(c.s.substr(c.i, end - c.i), type);
                if (v.is_discarded()) break;
                c.i = end + markers::kGemmaStrDelim.size();
            }
        } else if (!read_value(c, v, 0, type.empty() ? nullptr : &type) || c.done()) {
            // a cut nested value, or a bare value the turn ended on without a
            // delimiter: both are omitted
            break;
        }
        // a cut delimited string ran to the turn's end: it goes in as the
        // prefix it is, no delimiter after it
        if (cut_str != std::string_view::npos) {
            if (!first) a += ",";
            a += json(key).dump() + ":";
            append_partial_json_string(a, rtrim_partial_codepoint(c.s.substr(cut_str)));
            break;
        }
        // a closed pair counts only once its delimiter is there
        c.skip_ws();
        const bool obj_end = !c.done() && c.s[c.i] == '}';
        if (!obj_end && !c.eat(",")) break;
        if (!first) a += ",";
        first = false;
        a += json(key).dump() + ":" + v.dump();
        if (obj_end) { a += "}"; break; }
        if (c.done()) break;                                // nothing follows the comma
    }
    out.arguments = std::move(a);
    return true;
}

ToolCallParse parse_gemma_tool_calls(std::string_view text, const ToolSchemas* schemas, ParseEnd end) {
    ToolCallParse result;
    const std::string_view open_m  = markers::kGemmaToolOpen;
    const std::string_view close_m = markers::kGemmaToolClose;
    size_t cursor = 0;
    while (cursor <= text.size()) {
        const size_t open = text.find(open_m, cursor);
        if (open == std::string_view::npos) {
            result.content.append(text.substr(cursor));
            break;
        }
        result.content.append(text.substr(cursor, open - cursor));
        const size_t body_start = open + open_m.size();
        const size_t close      = text.find(close_m, body_start);
        if (close == std::string_view::npos) {
            result.truncated = true;
            ToolCall call;
            call.id = log::format("call_%zu", result.calls.size());
            if (end != ParseEnd::text && cut_gemma_body(text.substr(body_start), schemas, call)) {
                call.incomplete = true;
                result.calls.push_back(std::move(call));
                break;   // the cut block's markup is consumed
            }
            // Unterminated block: hand the raw remainder back rather than
            // swallowing what the model produced.
            result.content.append(text.substr(open));
            break;
        }
        ToolCall call;
        call.id = log::format("call_%zu", result.calls.size());
        if (parse_gemma_body(text.substr(body_start, close - body_start), schemas, call)) {
            result.calls.push_back(std::move(call));
        } else {
            result.content.append(text.substr(open, close + close_m.size() - open));
        }
        cursor = close + close_m.size();
    }
    return result;
}


// ---- Inkling 2 Mini's call form -------------------------------------------
// One block per call, as mainline's common/parsers/inkling.cpp builds it:
//   <|message_model|>NAME<|content_invoke_tool_json|>
//   {"name":"NAME","args":{...}}<|end_message|>
// (0003-chat-implement-inkling-parser-32381.patch, common/parsers/inkling.cpp:
// `open` and `tool_choice`). The header name and the JSON name must agree; the
// arguments are one JSON object, whose strings may contain the block closer.

// The brace/string-balanced walk over one JSON object, shared by the parsers
// whose body is an object (Inkling's `args`, Harmony's arguments): `text[start]`
// is the opening brace. A string's braces and quotes are skipped, so a heredoc
// value may contain the closer. `closed` says the object balanced before the end
// of the text; `end` is the byte after the closing brace, or the byte the scan
// stopped at (the end of the text) when it did not; `open_string` says a string
// was still unterminated there, which is a different line in the log.
struct ObjectWalk {
    size_t end        = 0;
    bool   closed     = false;
    bool   open_string = false;
};

ObjectWalk walk_json_object(std::string_view text, size_t start) {
    ObjectWalk w;
    int  depth = 0;
    bool in_str = false, escaped = false;
    size_t i = start;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (in_str) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{') ++depth;
        else if (c == '}' && --depth == 0) {
            w.end    = i + 1;   // past the closing brace
            w.closed = true;
            return w;
        }
    }
    w.end        = i;
    w.open_string = in_str;
    return w;
}

// A JSON exception's text as one log line: nlohmann appends "; last read:
// '<the token so far>'", which for a string is the model's text up to the
// failure (a whole heredoc, newlines and all) and is cut here; any control
// byte left is written as \xNN.
std::string one_line_json_error(std::string_view what) {
    const size_t cut = what.find("; last read");
    if (cut != std::string_view::npos) what = what.substr(0, cut);
    std::string out;
    for (const char c : what) {
        if (static_cast<unsigned char>(c) < 0x20) out += log::format("\\x%02X", static_cast<unsigned>(static_cast<unsigned char>(c)));
        else out += c;
    }
    return out;
}

ToolCallParse parse_inkling_tool_calls(std::string_view text, ParseEnd end) {
    ToolCallParse result;
    size_t cursor = 0;
    while (cursor <= text.size()) {
        const size_t tj = text.find(markers::kInkContentToolJson, cursor);
        if (tj == std::string_view::npos) {
            result.content.append(text.substr(cursor));
            break;
        }
        const size_t h = text.rfind(markers::kInkMessageModel, tj);
        if (h == std::string_view::npos || h < cursor) {
            // A call marker outside a header block: not this parser's form.
            result.content.append(text.substr(cursor));
            break;
        }
        const size_t name_start = h + markers::kInkMessageModel.size();
        // The header must be this block's: a closer between it and the tool
        // marker means the header introduced an earlier block, not the call.
        if (text.find(markers::kInkEndMessage, name_start) < tj) {
            result.content.append(text.substr(cursor));
            break;
        }
        const std::string name(text::trim(text.substr(name_start, tj - name_start)));
        const size_t json_start = tj + markers::kInkContentToolJson.size();
        if (json_start >= text.size() || text[json_start] != '{') {
            result.truncated = true;
            // The marker closed but no object byte arrived: the header's name
            // is complete, nothing of the object was generated.
            if (end != ParseEnd::text) {
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                call.incomplete = true;
                result.content.append(text.substr(cursor, h - cursor));
                result.calls.push_back(std::move(call));
                break;
            }
            result.reject_reason = "no '{' after the call marker";
            result.reject_offset = json_start - h;
            result.content.append(text.substr(cursor));
            break;
        }
        const ObjectWalk walk = walk_json_object(text, json_start);
        const size_t     json_end = walk.end;
        if (!walk.closed) {
            result.truncated = true;
            // The object itself reached the cut (unbalanced braces or an open
            // string): the call marker and the header's name are complete,
            // nothing was generated, and the block's markup is consumed.
            if (end != ParseEnd::text) {
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                // The "args" key inside the cut object is part of the
                // generated call: its value is the raw prefix, byte for byte,
                // trailing whitespace dropped. A cut before the key, a cut
                // key, or a cut inside an earlier member's value leaves it
                // empty.
                size_t q = json_start + 1;
                auto skip = [&]() {
                    while (q < json_end && (text[q] == ' ' || text[q] == '\n' ||
                                           text[q] == '\t' || text[q] == '\r'))
                        ++q;
                };
                for (int step = 0; step < 2; ++step) {
                    skip();
                    if (q >= json_end || text[q] != '"') break;
                    std::string k, val;
                    if (!read_json_string(text, q, k)) break;   // a cut key
                    skip();
                    if (q >= json_end || text[q] != ':') break;
                    ++q;
                    skip();
                    if (k == "args") {
                        call.arguments = std::string(rtrim_partial_codepoint(
                            rtrim_ws(text.substr(q, json_end - q))));
                        break;
                    }
                    if (q >= json_end) break;
                    if (text[q] == '"') {
                        if (!read_json_string(text, q, val)) break;   // cut inside this value
                    } else {
                        const size_t stop = text.find_first_of(",}", q);
                        if (stop == std::string_view::npos || stop >= json_end) break;
                        q = stop;
                    }
                    if (q < json_end && text[q] == ',') { ++q; continue; }
                    break;
                }
                call.incomplete = true;
                result.content.append(text.substr(cursor, h - cursor));
                result.calls.push_back(std::move(call));
                break;
            }
            result.reject_reason = walk.open_string
                                      ? "the object never closes: a string is still open at the end of the text"
                                      : "the object never closes: unbalanced braces";
            result.reject_offset = json_end - h;
            result.content.append(text.substr(cursor));
            break;
        }
        json parsed;
        try {
            parsed = json::parse(text.substr(json_start, json_end - json_start));
        } catch (const json::parse_error& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            // nlohmann's byte: the count of bytes read when it failed, so the
            // failing byte is the one before it (a raw TAB in a string points
            // at the TAB)
            result.reject_offset = json_start - h + (e.byte > 0 ? e.byte - 1 : 0);
            result.content.append(text.substr(cursor));
            break;
        } catch (const json::exception& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            result.reject_offset = json_start - h;
            result.content.append(text.substr(cursor));
            break;
        }
        const bool named = parsed.is_object() && parsed.contains("name") &&
                           parsed["name"].is_string() && parsed["name"].get<std::string>() == name &&
                           parsed.contains("args") && parsed["args"].is_object();
        const size_t close_at = text.substr(json_end, markers::kInkEndMessage.size()) ==
                                        markers::kInkEndMessage
                                    ? json_end + markers::kInkEndMessage.size()
                                    : std::string_view::npos;
        // The object closed and the pair is valid but the block's closer
        // never arrived: in item mode the whole generated arguments are
        // reported and the turn is truncated. A mismatch keeps today's
        // reject: the cut rule covers cut objects, not malformed closed ones.
        // Bytes after the object only count as the closer's start when they
        // are exactly a non-empty prefix of it; one, two of them are the start
        // of any marker and mean the same reject as other trailing text.
        const std::string_view rest = text.substr(json_end);
        const bool closer_start = !rest.empty() && rest.size() < markers::kInkEndMessage.size() &&
                                  rest.size() >= 3 &&
                                  markers::kInkEndMessage.substr(0, rest.size()) == rest;
        if (end != ParseEnd::text && named && close_at == std::string_view::npos &&
            (rest.empty() || closer_start)) {
            result.truncated = true;
            ToolCall call;
            call.id        = log::format("call_%zu", result.calls.size());
            call.name      = name;
            call.arguments = parsed["args"].dump();
            call.incomplete = true;
            result.content.append(text.substr(cursor, h - cursor));
            result.calls.push_back(std::move(call));
            break;
        }
        if (!named) {
            result.truncated     = true;
            // no model text in the line: the header's name is whatever the
            // model wrote between the header and the marker
            result.reject_reason = "name / args mismatch: the object's \"name\" must be the header's name and "
                                   "\"args\" an object";
            result.reject_offset = json_start - h;
            result.content.append(text.substr(cursor));
            break;
        }
        if (close_at == std::string_view::npos) {
            result.truncated     = true;
            result.reject_reason = "no " + std::string(markers::kInkEndMessage) + " right after the object's '}'";
            result.reject_offset = json_end - h;
            result.content.append(text.substr(cursor));
            break;
        }
        ToolCall call;
        call.id        = log::format("call_%zu", result.calls.size());
        call.name      = name;
        call.arguments = parsed["args"].dump();
        result.content.append(text.substr(cursor, h - cursor));
        result.calls.push_back(std::move(call));
        cursor = close_at;
    }
    return result;
}

// --- HARMONY TOOL CALLS (gpt-oss) -------------------------------------------
//
// The channel form, which is what the model writes:
//   <|start|>assistant<|channel|>commentary to=functions.get_weather
//       <|constrain|>json<|message|>{"city":"Berlin"}<|end|>
// and the header form, the same block with the recipient moved in front of the
// channel and the channel name behind the header:
//   <|start|>assistant to=functions.lookup<|channel|>analysis<|message|>{"q":"x"}<|end|>
// Both orderings are real: llama.cpp's parser at the pin takes either
// (common/parsers/gpt-oss.cpp:117 and :121). The recipient is what makes a block
// a call: a `<|channel|>` block with no recipient is visible commentary and a
// `<|constrain|>` on a `final` channel is a reply format, so neither is a call.
// The name is not in a tag - it is the tail of the recipient - and the body
// between `<|message|>` and the closer is the arguments object.

// The recipient keyword, cut out of the marker table's prefix so that this file
// spells no marker (tests/test_markers.cpp reads tests/ and src/ alike).
constexpr std::string_view kHmRecipientKw = markers::kHarmonyFunctions.substr(0, 3);

bool hm_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

// The characters upstream's grammar spells [A-Za-z0-9_-], plus '.' because a
// recipient is dotted (`functions.search.api`).
bool hm_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.';
}

// The byte after `m` when it starts at `pos`, npos when it does not.
size_t hm_here(std::string_view text, size_t pos, std::string_view m) {
    return pos <= text.size() && text.size() - pos >= m.size() && text.compare(pos, m.size(), m) == 0
               ? pos + m.size()
               : std::string_view::npos;
}

size_t hm_skip_ws(std::string_view text, size_t pos) {
    while (pos < text.size() && hm_space(text[pos])) ++pos;
    return pos;
}

void hm_skip_word(std::string_view text, size_t& pos) {
    while (pos < text.size() && hm_word_char(text[pos])) ++pos;
}

// The byte after a recipient part - ` to=` and the name - when one begins at or
// after `pos`. A recipient is framing whether it names a tool or the return
// address upstream's stray-channel rule carries (` to=assistant`,
// gpt-oss.cpp:76), so this accepts both: only the functions prefix reaches the
// call path, and the rest must not stay in visible content either.
size_t hm_recipient_at(std::string_view text, size_t pos) {
    const size_t i = hm_skip_ws(text, pos);
    size_t       j = hm_here(text, i, kHmRecipientKw);
    if (j == std::string_view::npos) return std::string_view::npos;
    hm_skip_word(text, j);   // the dotted name after the ` to=`
    return j;
}

// Walk back over a block's lead: whitespace, a word, then `<|channel|>` or
// `<|start|>`, at most twice - a header is `[<|start|>]<role>[<|channel|>]<name>`
// and the recipient sits behind one of the two orderings. It stops at the first
// byte that cannot belong to such a lead, which for a real header is the byte
// after the previous block's closer. Used only to widen what is held from the
// client: stripping is not required to complete, so a lead that reaches too far
// costs one safe byte while a lead that stops short leaks a marker.
size_t hm_lead_back(std::string_view text, size_t from, size_t at) {
    size_t pos = at;
    for (int round = 0; round < 2 && pos > from; ++round) {
        size_t q = pos;
        while (q > from && hm_space(text[q - 1])) --q;
        const size_t word_end = q;
        while (q > from && hm_word_char(text[q - 1])) --q;
        if (q == word_end) break;   // no word before the recipient: not this block's lead
        const size_t chan = q >= markers::kHarmonyChannel.size() ? q - markers::kHarmonyChannel.size() : 0;
        if (chan >= from && hm_here(text, chan, markers::kHarmonyChannel) == q) { pos = chan; continue; }
        const size_t start = q >= markers::kHarmonyStart.size() ? q - markers::kHarmonyStart.size() : 0;
        if (start >= from && hm_here(text, start, markers::kHarmonyStart) == q) { pos = start; continue; }
        break;
    }
    return pos;
}

// Drop one block's framing - `<|start|>`, `<|channel|>`, `<|constrain|>` and the
// word after each, a recipient, `<|message|>`, `<|end|>` - and keep the text
// between them. Bytes this does not recognise stay as they are, which is the
// right failure: visible text nobody asked to hide.
std::string hm_strip(std::string_view seg) {
    std::string out;
    size_t      i = 0;
    while (i < seg.size()) {
        // The space upstream's grammar puts in front of a reply type belongs to
        // it (`optional(space + optional("<|constrain|>") + type)`), so it goes
        // with the marker and not into the text.
        if (hm_space(seg[i])) {
            size_t k = hm_skip_ws(seg, i);
            k = hm_here(seg, k, markers::kHarmonyConstrain);
            if (k != std::string_view::npos) { hm_skip_word(seg, k); i = k; continue; }
        }
        size_t j = hm_here(seg, i, markers::kHarmonyStart);
        if (j != std::string_view::npos) {
            hm_skip_word(seg, j);                     // the role, when present
            const size_t r = hm_recipient_at(seg, j);  // and its recipient
            i = r != std::string_view::npos ? r : j;
            continue;
        }
        j = hm_here(seg, i, markers::kHarmonyChannel);
        if (j != std::string_view::npos) {
            hm_skip_word(seg, j);                     // the channel name
            const size_t r = hm_recipient_at(seg, j);
            i = r != std::string_view::npos ? r : j;
            continue;
        }
        j = hm_here(seg, i, markers::kHarmonyConstrain);
        if (j != std::string_view::npos) { hm_skip_word(seg, j); i = j; continue; }   // the reply type
        j = hm_here(seg, i, markers::kHarmonyMessage);
        if (j != std::string_view::npos) { i = j; continue; }
        j = hm_here(seg, i, markers::kHarmonyEnd);
        if (j != std::string_view::npos) { i = j; continue; }   // the closer is framing, never text
        out += seg[i];
        ++i;
    }
    return out;
}

ToolCallParse parse_harmony_tool_calls(std::string_view text, const ToolSchemas* schemas, ParseEnd end) {
    ToolCallParse result;
    size_t        cursor = 0;
    while (cursor < text.size()) {
        const size_t at = text.find(markers::kHarmonyFunctions, cursor);
        if (at == std::string_view::npos) {
            result.content += hm_strip(text.substr(cursor));
            break;
        }
        // The block this recipient belongs to, walked back over its lead. What
        // came before is content of its own, framing stripped.
        const size_t block = hm_lead_back(text, cursor, at);
        result.content += hm_strip(text.substr(cursor, block - cursor));

        // `to=functions.<name>`: the name runs to the next whitespace or to the
        // next marker, every one of which opens with '<'.
        const size_t ns = at + markers::kHarmonyFunctions.size();
        size_t       np = ns;
        while (np < text.size() && !hm_space(text[np]) && text[np] != '<') ++np;
        const std::string name(text.substr(ns, np - ns));
        if (name.empty()) {
            result.truncated     = true;
            result.reject_reason = "the recipient names no function";
            result.reject_offset = at - block;
            result.content.append(text.substr(cursor));
            break;
        }
        if (schemas && !schemas->count(name)) {
            // The name comes from the channel, so nothing else here can bind it
            // to a declared tool: a function the operator never offered is a
            // reject, never a synthesized call - Inkling's rule for an
            // unsolicited `namespace.name` is the precedent (:431-439).
            result.truncated     = true;
            result.reject_reason = "unknown function \"" + name + "\": not among the declared tools";
            result.reject_offset = at - block;
            result.content.append(text.substr(cursor));
            break;
        }

        // The rest of the block's header: the channel (the header form carries
        // it after the recipient), an optional `<|constrain|>` and its type, and
        // the `<|message|>` that opens the body.
        size_t p           = np;
        bool   saw_message = false;
        bool   type_seen   = false;
        for (int guard = 0; guard < 8; ++guard) {
            p = hm_skip_ws(text, p);
            size_t q = hm_here(text, p, markers::kHarmonyChannel);
            if (q != std::string_view::npos) { hm_skip_word(text, q); p = q; continue; }
            q = hm_here(text, p, markers::kHarmonyStart);   // a header inside the block
            if (q != std::string_view::npos) { hm_skip_word(text, q); p = q; continue; }
            q = hm_here(text, p, markers::kHarmonyConstrain);
            if (q != std::string_view::npos) { hm_skip_word(text, q); p = q; continue; }
            q = hm_here(text, p, markers::kHarmonyMessage);
            if (q != std::string_view::npos) { p = q; saw_message = true; break; }
            q = hm_recipient_at(text, p);
            if (q != std::string_view::npos) { p = q; continue; }
            if (!type_seen) {
                // The reply type also arrives as a bare word, with no `<|constrain|>`
                // in front of it: the artifact's own template writes the call header
                // as `...<|channel|>commentary json<|message|>...`, and upstream's
                // grammar makes the marker optional around the type word
                // (common/parsers/gpt-oss.cpp:74-75, `constraint`). One word only,
                // so a body that is not an object still reaches the reject below.
                const size_t w = hm_skip_ws(text, p);
                size_t       e = w;
                hm_skip_word(text, e);
                if (e > w) { p = e; type_seen = true; continue; }
            }
            break;
        }
        p = hm_skip_ws(text, p);
        // A body no `<|message|>` opens, or one that opens with no '{', is not a
        // call this parser can bound; its bytes stay visible for whoever reads
        // the turn.
        if (!saw_message || p >= text.size() || text[p] != '{') {
            result.truncated     = true;
            result.reject_reason = saw_message ? "the call body opens with no '{'"
                                               : "the call channel carries no message marker";
            result.reject_offset = p - block;
            result.content.append(text.substr(cursor));
            break;
        }

        const ObjectWalk walk = walk_json_object(text, p);
        if (!walk.closed) {
            result.truncated = true;
            // --tool-call-cut item (DESIGN-190): the turn stopped in the middle
            // of the arguments object. The block's framing is consumed and the
            // call is emitted incomplete, its arguments the bytes the model had
            // generated - the object as it stands, trailing whitespace and a
            // codepoint the cut split dropped. This body is the arguments
            // object itself, so there is no `args` member to read out of it, as
            // there is in Inkling's pair; the raw prefix is the value.
            if (end != ParseEnd::text) {
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                call.arguments  = std::string(rtrim_partial_codepoint(
                    rtrim_ws(text.substr(p, walk.end - p))));
                call.incomplete = true;
                result.calls.push_back(std::move(call));
                break;
            }
            // A turn cut at length arrives here with the object half written.
            // The calls already whole stay emitted; this block's text stays
            // verbatim in the content, which is the tail the caller sees.
            result.truncated     = true;
            result.reject_reason = walk.open_string
                                       ? "the arguments object never closes: a string is still open at the end of the turn"
                                       : "the arguments object never closes: unbalanced braces at the end of the turn";
            result.reject_offset = walk.end - block;
            result.content.append(text.substr(cursor));
            break;
        }
        json parsed;
        try {
            parsed = json::parse(text.substr(p, walk.end - p));
        } catch (const json::parse_error& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            result.reject_offset = p - block + (e.byte > 0 ? e.byte - 1 : 0);
            result.content.append(text.substr(cursor));
            break;
        } catch (const json::exception& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            result.reject_offset = p - block;
            result.content.append(text.substr(cursor));
            break;
        }
        if (!parsed.is_object()) {
            result.truncated     = true;
            result.reject_reason = "the arguments are not a JSON object";
            result.reject_offset = p - block;
            result.content.append(text.substr(cursor));
            break;
        }
        size_t after      = hm_skip_ws(text, walk.end);
        bool   no_closer  = false;
        if (const size_t closed = hm_here(text, after, markers::kHarmonyEnd); closed != std::string_view::npos) {
            after = closed;   // the closer ends the block; the turn may hold the next
        } else if (const size_t called = hm_here(text, after, markers::kHarmonyCall);
                   called != std::string_view::npos) {
            // The form the model's own turn ends on: the arguments object, then the
            // call marker that stops generation (`<|message|>{..}<|call|>`). It is
            // framing, never body, and it is what the artifact's template writes for
            // a replayed call - so a turn that carries it is a whole call.
            after = called;
        } else if (after < text.size()) {
            // A non-empty prefix of one of the block's end markers at the end of the
            // turn is the block's own cut markup, not the model's data: in item mode
            // the finished object is the call, incomplete, its arguments exactly as
            // parsed. Text mode keeps today's reject.
            const std::string_view rest = text.substr(after);
            const bool closer_start =
                (!rest.empty() && rest.size() < markers::kHarmonyEnd.size() &&
                 markers::kHarmonyEnd.substr(0, rest.size()) == rest) ||
                (!rest.empty() && rest.size() < markers::kHarmonyCall.size() &&
                 markers::kHarmonyCall.substr(0, rest.size()) == rest);
            if (end != ParseEnd::text && closer_start) {
                result.truncated = true;
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                call.arguments  = parsed.dump();
                call.incomplete = true;
                result.calls.push_back(std::move(call));
                break;
            }
            result.truncated     = true;
            result.reject_reason = "no " + std::string(markers::kHarmonyEnd) + " or " +
                                   std::string(markers::kHarmonyCall) + " after the arguments object";
            result.reject_offset = after - block;
            result.content.append(text.substr(cursor));
            break;
        } else {
            // The turn ended on the whole object with no closer byte in it. In this
            // dialect the closer is an end-of-generation token: when the turn stopped
            // on it (eog_call_stop) the call is whole; any other finish leaves it a
            // cut, and the call is emitted either way (losing a call the model
            // finished is the worse failure for an agent).
            no_closer = end != ParseEnd::eog_call_stop;
        }
        // else: the turn ended on the whole object, with no closer in it. The
        // call is real and is emitted - losing a call the model finished is the
        // worse failure for an agent - and there is no framing
        // after it that could reach a client as text. In item mode the cut says
        // the block never closed, so the call is the last one and incomplete -
        // except where the dialect's closer ended the turn (eog_call_stop).
        if (end == ParseEnd::cut_call || end == ParseEnd::cut_call_stop) {
            if (no_closer) result.truncated = true;
        } else if (end == ParseEnd::eog_call_stop) {
            result.truncated = false;
        }

        ToolCall call;
        call.id        = log::format("call_%zu", result.calls.size());
        call.name      = name;
        call.arguments = parsed.dump();   // the block body is the arguments
        call.incomplete = end != ParseEnd::text && no_closer;
        result.calls.push_back(std::move(call));
        cursor = after;
    }
    return result;
}

// --- MUSE GLIMMER ATEM XML TOOL CALLS ---------------------------------------
//
// Muse Glimmer emits one tool call per message block (and parallel calls across
// consecutive messages), wrapped in ATEM tags:
//   <atem:function_calls>
//   <atem:invoke name="fn">
//   <atem:parameter name="k">value</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
// Per the model's template contract, string parameter values are NOT stripped
// of leading/trailing spaces or newlines, while lists/objects use JSON format
// and attribute values may carry standard XML entities.

std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0) { out += '&'; i += 4; continue; }
            if (s.compare(i, 6, "&quot;") == 0) { out += '"'; i += 5; continue; }
            if (s.compare(i, 5, "&#39;") == 0) { out += '\''; i += 4; continue; }
            if (s.compare(i, 6, "&apos;") == 0) { out += '\''; i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0) { out += '<'; i += 3; continue; }
            if (s.compare(i, 4, "&gt;") == 0) { out += '>'; i += 3; continue; }
        }
        out += s[i];
    }
    return out;
}

// Parse `name="..."` or `name='...'` inside the attribute section of an ATEM tag.
bool read_atem_name_attr(std::string_view attrs, std::string& name) {
    size_t i = 0;
    while (i < attrs.size()) {
        while (i < attrs.size() && hm_space(attrs[i])) ++i;
        const size_t ks = i;
        while (i < attrs.size() && !hm_space(attrs[i]) && attrs[i] != '=') ++i;
        const std::string_view key = attrs.substr(ks, i - ks);
        while (i < attrs.size() && hm_space(attrs[i])) ++i;
        if (i >= attrs.size() || attrs[i] != '=') return false;
        ++i;
        while (i < attrs.size() && hm_space(attrs[i])) ++i;
        if (i >= attrs.size() || (attrs[i] != '"' && attrs[i] != '\'')) return false;
        const char   quote = attrs[i++];
        const size_t vs    = i;
        const size_t ve    = attrs.find(quote, vs);
        if (ve == std::string_view::npos) return false;
        if (key == "name") {
            name = unescape_xml_attr(attrs.substr(vs, ve - vs));
            return !name.empty();
        }
        i = ve + 1;
    }
    return false;
}

// Find the closing `>` of an ATEM opening tag, skipping over quoted attribute values.
size_t find_atem_tag_end(std::string_view s, size_t from) {
    char in_quote = 0;
    for (size_t i = from; i < s.size(); ++i) {
        const char c = s[i];
        if (in_quote) {
            if (c == in_quote) in_quote = 0;
        } else if (c == '"' || c == '\'') {
            in_quote = c;
        } else if (c == '>') {
            return i;
        }
    }
    return std::string_view::npos;
}

json coerce_atem(std::string_view raw, const std::string& type) {
    if (!type.empty() && type != "string" && text::trim(raw) == "null") return nullptr;
    return coerce(raw, type);
}

bool parse_atem_invoke_body(std::string_view name, std::string_view body, const ToolSchemas* schemas,
                            ToolCall& out) {
    out.name = std::string(name);
    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }
    json   args   = json::object();
    size_t cursor = 0;
    while (cursor < body.size()) {
        const size_t p = body.find(markers::kAtemParamOpen, cursor);
        if (p == std::string_view::npos) break;
        const size_t after_tag = p + markers::kAtemParamOpen.size();
        if (after_tag < body.size() && !hm_space(body[after_tag]) && body[after_tag] != '>') {
            cursor = after_tag;
            continue;
        }
        const size_t tag_end = find_atem_tag_end(body, after_tag);
        if (tag_end == std::string_view::npos) break;
        std::string key;
        if (!read_atem_name_attr(body.substr(after_tag, tag_end - after_tag), key)) {
            cursor = tag_end + 1;
            continue;
        }
        const size_t val_start = tag_end + 1;
        size_t       val_end   = body.find(markers::kAtemParamClose, val_start);
        const bool   closed    = val_end != std::string_view::npos;
        if (!closed) val_end = body.size();
        // Spaces and newlines are NOT stripped from ATEM string values.
        const std::string_view raw = body.substr(val_start, val_end - val_start);
        std::string type;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) type = it->second;
        }
        args[key] = coerce_atem(raw, type);
        cursor    = closed ? val_end + markers::kAtemParamClose.size() : body.size();
    }
    out.arguments = args.dump();
    return true;
}

bool cut_atem_invoke_body(std::string_view name, std::string_view body, const ToolSchemas* schemas,
                          ToolCall& out) {
    out.name = std::string(name);
    const ParamTypes* types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(out.name);
        if (it != schemas->end()) types = &it->second;
    }
    std::string a     = "{";
    bool        first = true;
    size_t      cur   = 0;
    while (cur < body.size()) {
        const size_t p = body.find(markers::kAtemParamOpen, cur);
        if (p == std::string_view::npos) break;
        const size_t after_tag = p + markers::kAtemParamOpen.size();
        if (after_tag < body.size() && !hm_space(body[after_tag]) && body[after_tag] != '>') {
            cur = after_tag;
            continue;
        }
        const size_t tag_end = find_atem_tag_end(body, after_tag);
        if (tag_end == std::string_view::npos) break;
        std::string key;
        if (!read_atem_name_attr(body.substr(after_tag, tag_end - after_tag), key)) break;
        const size_t v    = tag_end + 1;
        const size_t vend = body.find(markers::kAtemParamClose, v);
        std::string  type;
        if (types != nullptr) {
            auto it = types->find(key);
            if (it != types->end()) type = it->second;
        }
        if (vend == std::string_view::npos) {
            if (!type.empty() && type != "string") break;
            std::string_view raw = body.substr(v);
            raw = raw.substr(0, raw.size() - partial_marker_len(raw, markers::kAtemParamClose));
            if (!first) a += ",";
            a += json(key).dump() + ":";
            append_partial_json_string(a, rtrim_partial_codepoint(raw));
            out.arguments = std::move(a);
            return true;
        }
        json value = coerce_atem(body.substr(v, vend - v), type);
        if (value.is_discarded()) break;
        if (!first) a += ",";
        a += json(key).dump() + ":" + value.dump();
        first = false;
        cur   = vend + markers::kAtemParamClose.size();
    }
    out.arguments = std::move(a);
    return true;
}

ToolCallParse parse_muse_glimmer_tool_calls(std::string_view text, const ToolSchemas* schemas,
                                            ParseEnd end) {
    ToolCallParse result;
    const std::string_view open_m  = markers::kAtemCallsOpen;
    const std::string_view close_m = markers::kAtemCallsClose;
    size_t cursor = 0;
    while (cursor <= text.size()) {
        const size_t open = text.find(open_m, cursor);
        if (open == std::string_view::npos) {
            result.content.append(text.substr(cursor));
            break;
        }
        result.content.append(text.substr(cursor, open - cursor));
        const size_t body_start = open + open_m.size();
        const size_t close      = text.find(close_m, body_start);
        if (close == std::string_view::npos) {
            result.truncated = true;
            if (end != ParseEnd::text) {
                const std::string_view tail = text.substr(body_start);
                const std::string_view body =
                    tail.substr(0, tail.size() - partial_marker_len(tail, close_m));
                size_t pos        = 0;
                size_t emitted    = 0;
                bool   had_cut    = false;
                while (pos < body.size()) {
                    const size_t inv = body.find(markers::kAtemInvokeOpen, pos);
                    if (inv == std::string_view::npos) break;
                    const size_t after = inv + markers::kAtemInvokeOpen.size();
                    if (after < body.size() && !hm_space(body[after]) && body[after] != '>') {
                        pos = after;
                        continue;
                    }
                    const size_t tag_end = find_atem_tag_end(body, after);
                    if (tag_end == std::string_view::npos) break;
                    std::string name;
                    if (!read_atem_name_attr(body.substr(after, tag_end - after), name)) break;
                    const size_t inv_body  = tag_end + 1;
                    const size_t inv_close = body.find(markers::kAtemInvokeClose, inv_body);
                    ToolCall call;
                    call.id = log::format("call_%zu", result.calls.size());
                    if (inv_close != std::string_view::npos) {
                        parse_atem_invoke_body(name, body.substr(inv_body, inv_close - inv_body), schemas, call);
                        result.calls.push_back(std::move(call));
                        ++emitted;
                        pos = inv_close + markers::kAtemInvokeClose.size();
                    } else {
                        cut_atem_invoke_body(name, body.substr(inv_body), schemas, call);
                        call.incomplete = true;
                        result.calls.push_back(std::move(call));
                        ++emitted;
                        had_cut = true;
                        break;
                    }
                }
                if (emitted > 0) {
                    if (!had_cut && end == ParseEnd::cut_call_stop) {
                        result.truncated = false;
                    } else if (!had_cut) {
                        result.calls.back().incomplete = true;
                    }
                    break;
                }
            }
            result.content.append(text.substr(open));
            break;
        }
        const std::string_view body = text.substr(body_start, close - body_start);
        size_t pos     = 0;
        size_t emitted = 0;
        while (pos < body.size()) {
            const size_t inv = body.find(markers::kAtemInvokeOpen, pos);
            if (inv == std::string_view::npos) break;
            const size_t after = inv + markers::kAtemInvokeOpen.size();
            if (after < body.size() && !hm_space(body[after]) && body[after] != '>') {
                pos = after;
                continue;
            }
            const size_t tag_end = find_atem_tag_end(body, after);
            if (tag_end == std::string_view::npos) break;
            std::string name;
            if (!read_atem_name_attr(body.substr(after, tag_end - after), name)) {
                pos = tag_end + 1;
                continue;
            }
            const size_t inv_body  = tag_end + 1;
            const size_t inv_close = body.find(markers::kAtemInvokeClose, inv_body);
            const size_t inv_end   = inv_close != std::string_view::npos ? inv_close : body.size();
            ToolCall call;
            call.id = log::format("call_%zu", result.calls.size());
            if (parse_atem_invoke_body(name, body.substr(inv_body, inv_end - inv_body), schemas, call)) {
                result.calls.push_back(std::move(call));
                ++emitted;
            }
            pos = inv_close != std::string_view::npos ? inv_close + markers::kAtemInvokeClose.size()
                                                      : body.size();
        }
        if (emitted == 0) {
            result.content.append(text.substr(open, close + close_m.size() - open));
        }
        cursor = close + close_m.size();
    }
    return result;
}

}  // namespace

std::string_view tool_call_open(ChatDialect dialect) {
    if (dialect.neutral()) return {};
    if (dialect.inkling()) return markers::kInkMessageModel;
    // A Harmony call block is named by its recipient, and both orderings carry
    // it: `<|channel|>commentary to=functions.f` and `<|start|>assistant
    // to=functions.f<|channel|>commentary`. The channel alone is not a call - a
    // recipient-less `commentary` is a visible message - so the earliest text
    // that says "this is a call" is the recipient prefix, and the hold-back
    // never lets it or a part of it reach a client.
    if (dialect.harmony()) return markers::kHarmonyFunctions;
    if (dialect.muse_glimmer()) return markers::kAtemCallsOpen;
    // Dory 2.0: the template teaches the Qwen3-Coder XML form (`<tool_call>`);
    // the bracket form is recognized in `tool_call_hold_point` as its second
    // marker, so an opener is the template's form here.
    if (dialect.dory2()) return kOpen;
    return dialect.gemma4() ? markers::kGemmaToolOpen : kOpen;
}
// The byte a streamed hold-back stops at, or npos when the text holds no call
// begin. The dialect's opener marks the earliest text that says "this is a
// call"; for a dialect that frames a call block with markers of its own, the
// client must not see the framing that precedes it either, because the split
// hands a call block's header to the content stream whole - so the hold-back
// stops at the block's lead instead of at the marker inside it.
std::size_t tool_call_hold_point(std::string_view text, std::size_t scan_from, ChatDialect dialect,
                                 std::string_view opener) {
    const std::size_t at = text.find(opener, scan_from);
    if (dialect.dory2()) {
        // Dory 2.0 carries two call openers: the template's `<tool_call>` and the
        // vocabulary's `kDory2ToolCalls` (the bracketed form). The hold stops at
        // whichever opens first.
        const std::size_t b = text.find(markers::kDory2ToolCalls, scan_from);
        return b != std::string_view::npos && (at == std::string_view::npos || b < at) ? b : at;
    }
    if (!dialect.harmony()) return at;
    // GPT-OSS writes the recipient in either order, and the channel-first one is
    // the form `<|channel|>commentary to=functions.f`: the channel marker begins
    // that block and sits before the recipient, so it is where the hold must
    // stop. A channel that names no recipient before its body opens is an
    // analysis or final block - visible content the split hands over with its
    // header stripped, and never a call - so it holds nothing back.
    std::size_t best = at;
    for (std::size_t ch = text.find(markers::kHarmonyChannel, scan_from);
         ch != std::string_view::npos && (best == std::string_view::npos || ch < best);
         ch = text.find(markers::kHarmonyChannel, ch + markers::kHarmonyChannel.size())) {
        // the block this channel marker opens, bounded by its body marker or its closer
        std::size_t stop = text.size();
        if (const std::size_t m = text.find(markers::kHarmonyMessage, ch); m != std::string_view::npos)
            stop = std::min(stop, m);
        if (const std::size_t e = text.find(markers::kHarmonyEnd, ch); e != std::string_view::npos)
            stop = std::min(stop, e);
        if (const std::size_t c = text.find(markers::kHarmonyCall, ch); c != std::string_view::npos)
            stop = std::min(stop, c);   // the call marker ends this block as well
        const std::size_t rec = text.find(markers::kHarmonyFunctions,
                                         ch + markers::kHarmonyChannel.size());
        if (rec == std::string_view::npos || rec >= stop) continue;   // not a call block
        best = ch;
        break;
    }
    return best == std::string_view::npos ? best : hm_lead_back(text, 0, best);
}

// The trailing bytes of a stream tail that could still grow into a call begin:
// held rather than sent, so a marker split across two pieces never goes out.
// A Harmony channel marker whose block has opened no body and closed no closer is
// such a tail even when it is whole: the recipient that would make it a call can
// still arrive in the next piece.
std::size_t tool_call_partial_hold(std::string_view text, ChatDialect dialect,
                                   std::string_view opener) {
    std::size_t hold = text::partial_stop_suffix(text, opener);
    if (dialect.dory2()) {
        // both of Dory 2.0's call openers: a split `<tool_call>` or `kDory2ToolCalls`
        // tail is held, not sent as answer text
        return std::max(hold, text::partial_stop_suffix(text, markers::kDory2ToolCalls));
    }
    if (!dialect.harmony()) {
        // A stream that is not Harmony's holds back its opener's tail and
        // nothing else: the caller's rule, unchanged.
        return hold;
    }
    // The call block's closer is framing too. A model that spells it in text
    // would otherwise show a client half of it.
    hold = std::max(hold, text::partial_stop_suffix(text, markers::kHarmonyEnd));
    hold = std::max(hold, text::partial_stop_suffix(text, markers::kHarmonyChannel));
    // A spelled call marker is a block end, so half of it is framing mid-arrival.
    hold = std::max(hold, text::partial_stop_suffix(text, markers::kHarmonyCall));
    // A Harmony header is decided only by what follows it: `<|start|>assistant`
    // turns into a call at its recipient and into a visible block at its content
    // marker. A tail that is still inside such a header - a block lead with no
    // recipient, no body marker and no closer behind it - is therefore held from
    // its lead rather than streamed and taken back a piece later, which is what
    // a header arriving in pieces would otherwise do.
    std::size_t base = 0;
    for (const std::string_view m : {markers::kHarmonyEnd, markers::kHarmonyMessage, markers::kHarmonyCall})
        if (const std::size_t p = text.rfind(m); p != std::string_view::npos && p + m.size() > base)
            base = p + m.size();
    const std::string_view tail = text.substr(base);
    const std::size_t      q    = hm_skip_ws(tail, 0);
    const std::string_view rest = tail.substr(std::min(q, tail.size()));
    const bool open_lead = hm_here(tail, q, markers::kHarmonyStart) != std::string_view::npos
                           || (!rest.empty() && rest.size() < markers::kHarmonyStart.size()
                              && rest == markers::kHarmonyStart.substr(0, rest.size()));
    if (open_lead && text.find(markers::kHarmonyFunctions, base) == std::string_view::npos)
        hold = std::max(hold, text.size() - (base + q));
    // an undecided channel marker with no body and no closer behind it: same rule
    if (const std::size_t ch = text.rfind(markers::kHarmonyChannel); ch != std::string_view::npos) {
        const bool decided = text.find(markers::kHarmonyMessage, ch) != std::string_view::npos
                             || text.find(markers::kHarmonyEnd, ch) != std::string_view::npos
                             || text.find(markers::kHarmonyCall, ch) != std::string_view::npos;
        if (!decided) hold = std::max(hold, text.size() - hm_lead_back(text, 0, ch));
    }
    return hold;
}

std::size_t tool_call_scan_overlap(ChatDialect dialect, std::string_view opener) {
    std::size_t longest = opener.size();
    if (dialect.dory2()) longest = std::max(longest, markers::kDory2ToolCalls.size());
    return longest > 0 ? longest - 1 : 0;
}

std::string_view tool_call_close(ChatDialect dialect) {
    if (dialect.neutral()) return {};
    if (dialect.inkling()) return markers::kInkEndMessage;
    if (dialect.harmony()) return markers::kHarmonyEnd;   // every block, call or not
    if (dialect.muse_glimmer()) return markers::kAtemCallsClose;
    if (dialect.dory2()) return kClose;
    return dialect.gemma4() ? markers::kGemmaToolClose : kClose;
}

std::string tool_call_reject_message(const ToolCallParse& parsed, ChatDialect dialect) {
    const std::string opener(tool_call_open(dialect));
    if (parsed.reject_reason.empty()) return "unterminated " + opener + " block";
    std::string out = opener + " block rejected: " + parsed.reject_reason;
    if (parsed.reject_offset != std::string::npos) out += log::format(" (at byte %zu of the block)", parsed.reject_offset);
    return out;
}

const ToolCallTags& tool_call_tags() {
    static const ToolCallTags t{kOpen, kClose, kFnOpen, kFnClose, kParamOpen, kParamEnd};
    return t;
}


namespace {

// Parses the `<tool_call>` block whose opener opens at `open` in `text`; the gap
// since the caller's cursor is already appended. Returns the byte after a
// closed block (or the cut block in item mode), or npos when the scan stops
// with the block returned as raw content. Shared by parse_qwen_tool_calls and
// parse_dory2_tool_calls (the template teaches the same XML/JSON form).
std::size_t qwen_block_into(std::string_view text, std::size_t open, const ToolSchemas* schemas, ParseEnd end,
                            ToolCallParse& result) {
    const size_t body_start = open + kOpen.size();
    const size_t close      = text.find(kClose, body_start);
    if (close == std::string_view::npos) {
        // Unterminated block: hand the raw remainder back rather than
        // swallowing what the model produced. In item mode the cut block
        // is the model's work: the name plus the arguments generated up
        // to the cut, and the block's markup is consumed.
        result.truncated = true;
        if (end != ParseEnd::text) {
            ToolCall call;
            call.id = log::format("call_%zu", result.calls.size());
            // the exact closer bounds a closed block; here any prefix of it
            // at the end of the turn is the block's own cut markup, so the
            // generated work ends before it
            const std::string_view tail = text.substr(body_start);
            std::string_view body = tail.substr(0, tail.size() - partial_marker_len(tail, kClose));
            while (!body.empty() && (body.front() == ' ' || body.front() == '\t' ||
                                     body.front() == '\r' || body.front() == '\n'))
                body.remove_prefix(1);   // the tail's own bytes, spaces included, are the model's
            bool minted = false, whole_call = false;
            if (!body.empty() && body.front() == '{') {
                minted      = cut_qwen_json(body, call);
                call.incomplete = true;
            } else {
                std::string prose;   // the body's markup-free runs: the turn's text
                const int rc = cut_qwen_xml(body, schemas, end, call, prose);
                minted        = rc != kNoCall && !call.name.empty();
                whole_call    = rc == kWholeCall;
                call.incomplete = !whole_call;
                if (minted) result.content.append(prose);
            }
            if (minted) {
                // a whole call at a natural stop: no block is left open
                if (whole_call) result.truncated = false;
                result.calls.push_back(std::move(call));
                return std::string_view::npos;
            }
        }
        result.content.append(text.substr(open));
        return std::string_view::npos;
    }

    const std::string_view body =
        text::trim(text.substr(body_start, close - body_start));

    ToolCall call;
    call.id = log::format("call_%zu", result.calls.size());

    const bool parsed = !body.empty() && body.front() == '{'
                            ? parse_json_body(body, call)
                            : parse_xml_body(body, schemas, call);

    if (parsed) {
        result.calls.push_back(std::move(call));
    } else {
        // Unrecognised body. Keeping the block verbatim in the content is
        // the lesser evil: the caller can see what arrived.
        result.content.append(text.substr(open, close + kClose.size() - open));
    }
    return close + kClose.size();
}

}  // namespace

ToolCallParse parse_qwen_tool_calls(std::string_view text, const ToolSchemas* schemas, ParseEnd end) {
    ToolCallParse result;

    size_t cursor = 0;
    while (cursor <= text.size()) {
        const size_t open = text.find(kOpen, cursor);
        if (open == std::string_view::npos) {
            result.content.append(text.substr(cursor));
            break;
        }
        result.content.append(text.substr(cursor, open - cursor));
        const size_t next = qwen_block_into(text, open, schemas, end, result);
        if (next == std::string_view::npos) break;
        cursor = next;
    }

    return result;
}

// Dory 2.0's bracketed call form: kDory2ToolCalls/kDory2Args{...} (the template
// teaches the Qwen3-Coder XML form above; its vocabulary also carries
// kDory2ToolCalls as one special token). The name runs from the opener to kDory2Args,
// trimmed; the arguments are one JSON object (the OpenAI contract). The object's
// closing brace ends the block: there is no wrapper closer.
ToolCallParse parse_dory2_tool_calls(std::string_view text, const ToolSchemas* schemas, ParseEnd end) {
    ToolCallParse result;
    const std::string_view d2_open = markers::kDory2ToolCalls;
    const std::string_view d2_args = markers::kDory2Args;
    size_t cursor = 0;
    while (cursor <= text.size()) {
        const size_t q = text.find(kOpen, cursor);
        const size_t b = text.find(d2_open, cursor);
        if (q == std::string_view::npos && b == std::string_view::npos) {
            result.content.append(text.substr(cursor));
            break;
        }
        const bool bracket = (q == std::string_view::npos) || (b != std::string_view::npos && b < q);
        const size_t open  = bracket ? b : q;
        result.content.append(text.substr(cursor, open - cursor));
        if (!bracket) {
            const size_t next = qwen_block_into(text, open, schemas, end, result);
            if (next == std::string_view::npos) break;
            cursor = next;
            continue;
        }

        // kDory2ToolCalls/kDory2Args{json}
        const size_t body_start = open + d2_open.size();
        const size_t next_open  = text.find(d2_open, body_start);
        const size_t args_at    = text.find(d2_args, body_start);
        if (args_at == std::string_view::npos ||
            (next_open != std::string_view::npos && next_open < args_at)) {
            // no args marker for this opener before the text ends or another opener
            // begins: a malformed prefix, not the next call's arguments
            result.truncated = true;
            if (end != ParseEnd::text) {
                // the turn ended before kDory2Args: any partial kDory2Args prefix at the
                // end is the marker being generated, not the name; a later opener bounds
                // the name too
                const size_t bound = next_open != std::string_view::npos ? next_open : text.size();
                std::string_view tail = text.substr(body_start, bound - body_start);
                const size_t p = partial_marker_len(tail, d2_args);
                tail             = tail.substr(0, tail.size() - p);
                const std::string name(text::trim(tail));
                if (!name.empty()) {
                    ToolCall call;
                    call.id         = log::format("call_%zu", result.calls.size());
                    call.name       = name;
                    call.incomplete = true;
                    result.calls.push_back(std::move(call));
                    break;
                }
            }
            result.reject_reason = result.reject_reason.empty() ? "no " + std::string(d2_args) + " after the call opener"
                                                               : result.reject_reason;
            result.reject_offset = open;
            result.content.append(text.substr(open));
            break;
        }
        const std::string name(text::trim(text.substr(body_start, args_at - body_start)));
        if (name.empty()) {
            result.truncated     = true;
            result.reject_reason = "the call names no function";
            result.reject_offset = args_at - open;
            result.content.append(text.substr(open));
            break;
        }
        size_t p = args_at + d2_args.size();
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
        if (p >= text.size()) {
            result.truncated = true;
            if (end != ParseEnd::text) {
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                call.incomplete = true;
                result.calls.push_back(std::move(call));
                break;
            }
            result.reject_reason = "no '{' after the call's argument marker";
            result.reject_offset = p - open;
            result.content.append(text.substr(open));
            break;
        }
        if (text[p] != '{') {
            result.truncated     = true;
            result.reject_reason = "the arguments open with no '{'";
            result.reject_offset = p - open;
            result.content.append(text.substr(open));
            break;
        }
        const ObjectWalk walk = walk_json_object(text, p);
        if (!walk.closed) {
            result.truncated = true;
            if (end != ParseEnd::text) {
                // the turn ended inside the arguments object: the call is minted
                // incomplete, its arguments the generated prefix as it stands
                ToolCall call;
                call.id         = log::format("call_%zu", result.calls.size());
                call.name       = name;
                call.arguments  = std::string(rtrim_partial_codepoint(rtrim_ws(text.substr(p, walk.end - p))));
                call.incomplete = true;
                result.calls.push_back(std::move(call));
                break;
            }
            result.reject_reason = walk.open_string
                                       ? "the arguments object never closes: a string is still open at the end of the text"
                                       : "the arguments object never closes: unbalanced braces";
            result.reject_offset = walk.end - open;
            result.content.append(text.substr(open));
            break;
        }
        json parsed;
        try {
            parsed = json::parse(text.substr(p, walk.end - p));
        } catch (const json::parse_error& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            result.reject_offset = p - open + (e.byte > 0 ? e.byte - 1 : 0);
            result.content.append(text.substr(open));
            break;
        } catch (const json::exception& e) {
            result.truncated     = true;
            result.reject_reason = "JSON parse error: " + one_line_json_error(e.what());
            result.reject_offset = p - open;
            result.content.append(text.substr(open));
            break;
        }
        if (!parsed.is_object()) {
            result.truncated     = true;
            result.reject_reason = "the arguments are not a JSON object";
            result.reject_offset = p - open;
            result.content.append(text.substr(open));
            break;
        }
        ToolCall call;
        call.id        = log::format("call_%zu", result.calls.size());
        call.name      = name;
        call.arguments = parsed.dump();
        result.calls.push_back(std::move(call));
        cursor = walk.end;
    }
    return result;
}

ToolCallParse parse_tool_calls(std::string_view text, ChatDialect dialect, const ToolSchemas* schemas, ParseEnd end) {
    if (dialect.neutral()) {   // "runs" parses no calls
        ToolCallParse plain;
        plain.content = std::string(text);
        return plain;
    }
    if (dialect.inkling()) return parse_inkling_tool_calls(text, end);
    if (dialect.harmony()) return parse_harmony_tool_calls(text, schemas, end);
    if (dialect.muse_glimmer()) return parse_muse_glimmer_tool_calls(text, schemas, end);
    if (dialect.dory2()) return parse_dory2_tool_calls(text, schemas, end);
    return dialect.gemma4() ? parse_gemma_tool_calls(text, schemas, end)
                            : parse_qwen_tool_calls(text, schemas, end);
}

namespace {

// N of an id spelled exactly call_<decimal digits>; false for any other id
// (a client's own "toolu_abc", OpenAI's "call_" + letters, a sign, a space).
bool call_number(std::string_view id, size_t& n) {
    constexpr std::string_view kPrefix = "call_";
    if (id.size() <= kPrefix.size() || id.substr(0, kPrefix.size()) != kPrefix) return false;
    const std::string_view digits = id.substr(kPrefix.size());
    for (const char c : digits) {
        if (c < '0' || c > '9') return false;
    }
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), n);
    // out of range is ignored too, and so is the upper half of size_t, so that
    // base + i in number_calls cannot wrap back to call_0
    return ec == std::errc() && end == digits.data() + digits.size() &&
           n < std::numeric_limits<size_t>::max() / 2;
}

}  // namespace

size_t next_call_index(const ChatRequest& req) {
    size_t next = 0;
    auto   see  = [&](const std::string& id) {
        size_t n = 0;
        if (call_number(id, n) && n + 1 > next) next = n + 1;
    };
    for (const ChatMessage& m : req.messages) {
        see(m.tool_call_id);
        for (const ToolCall& c : m.tool_calls) see(c.id);
    }
    return next;
}

void number_calls(std::vector<ToolCall>& calls, size_t base) {
    for (size_t i = 0; i < calls.size(); ++i) calls[i].id = log::format("call_%zu", base + i);
}

}  // namespace lgc
