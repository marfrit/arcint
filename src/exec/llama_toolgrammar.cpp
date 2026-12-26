#include "exec/llama_toolgrammar.h"

#include <cmath>
#include <stdexcept>

#include "core/toolgrammar.h"
#include "exec/backend.h"
#include "util/log.h"

namespace lgc {
namespace {

// common/common.cpp's regex_escape at the pin (the same character set): a WORD trigger that is
// not one token becomes a pattern that matches the word literally.
std::string regex_escape(const std::string& s) {
    static const std::string special = "^$.|?*+()[]{}\\";
    std::string              out;
    for (char c : s) {
        if (special.find(c) != std::string::npos) out += '\\';
        out += c;
    }
    return out;
}

}  // namespace

LlamaToolGrammar::LlamaToolGrammar(const llama_vocab* vocab, const std::vector<ToolSpec>& tools, bool parallel,
                                   ChatDialect dialect) {
    const bool inkling = dialect.inkling();
    const bool dory2   = dialect.dory2();
    vocab_             = vocab;
    inkling_           = inkling;
    try {
        gbnf_ = inkling ? generate_inkling_tool_grammar(tools, parallel)
                 : dory2 ? generate_dory2_tool_grammar(tools, parallel)
                         : generate_tool_grammar(tools, parallel);
    } catch (const std::invalid_argument& e) {
        // the client's schema: a 400, before any token (handlers.cpp guarded())
        throw InputError(std::string("tool_grammar: ") + e.what());
    }
    if (gbnf_.empty()) throw std::runtime_error("tool grammar: no tools declared");

    std::vector<llama_token> trigger_tokens;
    std::vector<std::string> patterns;
    if (inkling) {
        // the header is a special token, but the trigger is the header AND a
        // following character other than `<` (mainline's inkling.cpp): a
        // pattern, never a token
        patterns.push_back(inkling_tool_grammar_trigger_pattern());
    } else {
        // Dory 2.0 has two opener words (the template's `<tool_call>` and the
        // vocabulary's `kDory2ToolCalls`); every other dialect one.
        const std::vector<std::string> openers = dory2 ? dory2_tool_grammar_triggers()
                                                       : std::vector<std::string>{ tool_grammar_trigger() };
        for (const std::string& opener : openers) {
            std::vector<llama_token> ids(opener.size() + 4);
            const int n = llama_tokenize(vocab, opener.c_str(), static_cast<int32_t>(opener.size()), ids.data(),
                                         static_cast<int32_t>(ids.size()), /*add_special*/ false, /*parse_special*/ true);
            if (n == 1) {
                trigger_tokens.push_back(ids[0]);
            } else {
                patterns.push_back(regex_escape(opener));
            }
        }
        trigger_is_token_ = !trigger_tokens.empty() && patterns.empty();
    }
    std::vector<const char*> patterns_c;
    for (const std::string& p : patterns) patterns_c.push_back(p.c_str());

    smpl_ = llama_sampler_init_grammar_lazy_patterns(vocab, gbnf_.c_str(), "root", patterns_c.data(), patterns_c.size(),
                                                     trigger_tokens.data(), trigger_tokens.size());
    if (smpl_ == nullptr) throw std::runtime_error("tool grammar: llama.cpp failed to parse the grammar");
}

LlamaToolGrammar::~LlamaToolGrammar() {
    if (smpl_ != nullptr) llama_sampler_free(smpl_);
}

bool LlamaToolGrammar::allows(int token) {
    if (broken_) return true;
    llama_token_data       d{ token, 1.0f, 0.0f };
    llama_token_data_array a{ &d, 1, -1, false };
    // Guarded exactly as accept() guards the same engine call: a refusal that
    // surfaces as a thrown exception (an artifact/pin change making apply
    // throw) breaks the constraint instead of escaping sample() as a 500
    // mid-stream.
    try {
        llama_sampler_apply(smpl_, &a);
    } catch (const std::exception& e) {
        broken_ = true;
        note_desync(token, e.what());
        return true;
    }
    return d.logit != -INFINITY;
}

void LlamaToolGrammar::mask(float* logits, size_t vocab) {
    if (broken_) return;
    ++rejections_;
    // Only the tokens still in play: a logit already at -inf (the think mask)
    // needs no grammar test, and the apply decodes every candidate it is given.
    cand_.clear();
    cand_.reserve(vocab);
    for (size_t i = 0; i < vocab; ++i)
        if (logits[i] != -INFINITY) cand_.push_back({ static_cast<llama_token>(i), logits[i], 0.0f });
    llama_token_data_array a{ cand_.data(), cand_.size(), -1, false };
    // Guarded like allows(): sample() reaches mask() right after a refused
    // draw, and the engine call can throw there as well (a pin or artifact
    // change), which must break the constraint (fail open, counted) rather
    // than escape the decode loop as a 500 mid-stream.
    try {
        llama_sampler_apply(smpl_, &a);
    } catch (const std::exception& e) {
        broken_ = true;
        note_desync(-1, e.what());
        return;   // fail open: the redraw draws from the unmasked row
    }
    for (const llama_token_data& d : cand_)
        if (d.logit == -INFINITY) logits[static_cast<size_t>(d.id)] = -INFINITY;
}

void LlamaToolGrammar::accept(int token) {
    if (inkling_) {
        char      buf[256];
        const int n = llama_token_to_piece(vocab_, token, buf, sizeof buf, 0, /*special*/ true);
        if (n > 0) watch_.feed(std::string_view(buf, static_cast<size_t>(n)));
    }
    if (broken_) return;
    // Never feed a token the grammar rejects: llama.cpp aborts the process on
    // an end-of-generation token outside a complete stack and throws on any
    // other. The sampler only hands over tokens that passed allows(), so this
    // is the guard for a path that bypassed it. A desync breaks the
    // constraint -- counted, and said once at error level, so the operator
    // and the stats line both learn the turn is unconstrained -- and the
    // request then goes on unconstrained, rather than taking the server down.
    if (!allows(token)) {
        broken_ = true;
        note_desync(token, "token is outside the tool-call grammar");
        return;
    }
    try {
        llama_sampler_accept(smpl_, token);
    } catch (const std::exception& e) {
        broken_ = true;
        note_desync(token, e.what());
    }
}

}  // namespace lgc
