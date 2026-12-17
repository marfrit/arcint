#pragma once

// A lane's state, cleared on every exit of the scope that owns it.
//
// The backends write a lane's KV cells (and the token list and checkpoints that
// describe them) while a request runs, and the language path's prefill trims a
// lane only when its own token list is longer than the prefix it still matches
// (exec/backend_llama.cpp, generate: `if (common < have.size())`). A path that
// leaves cells behind while the token list says the lane is empty therefore
// makes the next prefill decode at position 0 onto occupied cells.
//
// The rule that avoids it is: the lane is cleared on entry AND on every exit --
// the ordinary return, an early `return false`, and a throw alike. This template
// is that rule in one place; the backend hands it its own clear, so a caller
// cannot forget the exits (they are the destructor, not a line to remember).
//
// Not thread-safe and not locked: the caller holds its context mutex for the
// whole scope, as every backend path that owns a lane does.
#include <utility>

namespace lgc {

template <class Clear>
class LaneGuard {
public:
    explicit LaneGuard(Clear clear) : clear_(std::move(clear)) { clear_(); }
    ~LaneGuard() { clear_(); }

    LaneGuard(const LaneGuard&)            = delete;
    LaneGuard& operator=(const LaneGuard&) = delete;

    // The scope's own clear between two requests on one lane (an embedding
    // batch's inputs are each decoded onto an empty lane).
    void clear_now() { clear_(); }

private:
    Clear clear_;
};

}  // namespace lgc
