// The decode lane's argmax-only flag (llama_set_logits_argmax_only) as a scope: armed for one decode call and
// cleared on every path out of it, a throw from the decode included. A flag left set is a cost, not a wrong
// value: llama_get_logits_late still returns the row, so the next caller that wanted the row reads it anyway,
// while a caller that does not ask for the argmax pays for a fold nobody uses.
//
// The setter is the context's own function, given as a template parameter, so the rule is testable without a
// llama context (tests/test_logits_argmax_scope.cpp).
#pragma once

namespace lgc {

template <class Ctx, void (*Set)(Ctx *, bool)>
class LogitsArgmaxScope {
public:
    explicit LogitsArgmaxScope(Ctx * ctx) : ctx_(ctx) {}
    LogitsArgmaxScope(const LogitsArgmaxScope &)             = delete;
    LogitsArgmaxScope & operator=(const LogitsArgmaxScope &) = delete;
    ~LogitsArgmaxScope() { clear(); }

    // the flag on for this decode; clear() (or the destructor) takes it off again
    void arm() {
        Set(ctx_, true);
        armed_ = true;
    }

    // the flag off, once: a second call does nothing
    void clear() {
        if (armed_) {
            Set(ctx_, false);
            armed_ = false;
        }
    }

private:
    Ctx * ctx_;
    bool  armed_ = false;
};

}  // namespace lgc