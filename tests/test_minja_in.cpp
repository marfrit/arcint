#include <minja/chat-template.hpp>
#include "harness.h"

#include <string>

// `x in <sequence>` is membership by equality, as Jinja2 and llama.cpp's own
// jinja engine (`common/jinja/value.cpp`, `test_is_in`) do it. minja's
// `Value::contains(const Value &)` skipped every element whose `to_bool()` was
// false, so a `none`, `false`, `0` or empty string that WAS in the sequence
// counted as absent. Qwen4's own template reads this shape:
// `item.get('type') in (none, 'text')` must take the present branch for an item
// that carries only text, and a missing `type` gets `none`.

namespace {

std::string render(const std::string& src) {
    auto root = minja::Parser::parse(src, {});
    auto ctx  = minja::Context::make(minja::Value::object());
    return root->render(ctx);
}

}  // namespace

TEST(minja_in_test_sees_falsy_members) {
    CHECK_EQ(render("{{ none in (none, 'text') }}"), std::string("True"));
    CHECK_EQ(render("{{ false in (false, 'text') }}"), std::string("True"));
    CHECK_EQ(render("{{ 0 in (0, 'text') }}"), std::string("True"));
    CHECK_EQ(render("{{ '' in ('', 'text') }}"), std::string("True"));
    // Still a membership test, not a "value is falsy" test: an absent needle
    // stays absent, and an object key is still found by its key.
    CHECK_EQ(render("{{ 'x' in (none, 'text') }}"), std::string("False"));
    CHECK_EQ(render("{{ none in {'a': 1} }}"), std::string("False"));
    CHECK_EQ(render("{{ 'a' in {'a': 1} }}"), std::string("True"));
}

// The template shape the defect reaches: an item carrying only `text` and no
// `type` is present in `(none, 'text')`, so its text renders rather than the
// else branch.
TEST(minja_in_test_none_member_reads_as_absent_field) {
    CHECK_EQ(render("{%- for item in [{'text': 'hi'}] -%}"
                    "{%- if item.get('type') in (none, 'text') -%}"
                    "{{ item.get('text', '') }}{%- else -%}other{%- endif -%}"
                    "{%- endfor -%}"),
             std::string("hi"));
}

// Chained method calls and subscripts on the result of a macro or function call
// (e.g. `visible_text(message.content).startswith('<tool_response>')` in
// Nanbeige 4.3 3B's embedded chat_template).
TEST(minja_postfix_chaining_after_call_expr) {
    CHECK_EQ(render("{%- macro visible_text(s) -%}{{ s }}{%- endmacro -%}"
                    "{%- if not(visible_text('<tool_response>ok</tool_response>').startswith('<tool_response>') "
                    "and visible_text('<tool_response>ok</tool_response>').endswith('</tool_response>')) -%}"
                    "no{%- else -%}yes{%- endif -%}"),
             std::string("yes"));
    CHECK_EQ(render("{%- macro visible_text(s) -%}{{ s }}{%- endmacro -%}"
                    "{{ visible_text('hello')[0:2] }}"),
             std::string("he"));
}
