// exec/lane_guard.h: a lane is cleared on ENTRY and on EVERY exit of the scope
// that owns it -- the ordinary return, an early `return false`, and a throw
// alike.
//
// The rule exists because of one measured defect class (exec/backend_llama.cpp,
// embed()): a lane's cells were cleared at the start of each input and not at
// the end, so after an embedding request slot_tokens_ was empty while cells
// 0..n-1 stayed occupied. The language path's prefill trims a lane only when its
// own token list is longer than the prefix it still matches, so with an empty
// list nothing was removed and the next prompt decoded at position 0 onto
// occupied cells. A device-free case cannot hold a real KV cache, but it can
// hold the rule the fix is made of: this file.
#include "exec/lane_guard.h"

#include "harness.h"

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lgc;

namespace {

// What the guard's clear did, in order: one entry per call.
struct Clears {
    std::vector<std::string> calls;

    LaneGuard<std::function<void()>> guard() {
        return LaneGuard<std::function<void()>>([this] { calls.push_back("clear"); });
    }
    size_t count() const { return calls.size(); }
};

// One body per exit kind, so the cases read as the exits they cover.
enum class Exit { Normal, EarlyFalse, Throw };

bool enters_and_leaves(Clears& c, Exit exit) {
    LaneGuard<std::function<void()>> lane = c.guard();
    if (c.count() != 1) return false;   // the ENTRY clear ran before the body
    switch (exit) {
        case Exit::Normal:     break;
        case Exit::EarlyFalse: return false;              // the early `return false` path
        case Exit::Throw:      throw std::runtime_error("the body failed");   // a throw
    }
    return true;
}

}  // namespace

// The three exits, each clearing exactly twice: once entering, once leaving.
TEST(lane_guard_clears_on_every_exit) {
    {
        Clears c;
        CHECK(enters_and_leaves(c, Exit::Normal));
        CHECK_EQ(c.count(), size_t{2});
    }
    {
        Clears c;
        CHECK(!enters_and_leaves(c, Exit::EarlyFalse));
        CHECK_EQ(c.count(), size_t{2});
    }
    {
        Clears c;
        bool caught = false;
        try {
            enters_and_leaves(c, Exit::Throw);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == "the body failed";
        }
        CHECK(caught);
        CHECK_EQ(c.count(), size_t{2});
    }
}

// The entry clear runs BEFORE the body's first statement, and the exit clear
// after its last: a guard that only cleared at the end would leave the first
// decode of a request on a lane nobody cleared, and one that only cleared at the
// start is the defect this header exists for.
TEST(lane_guard_orders_the_two_clears) {
    std::vector<std::string> order;
    {
        LaneGuard<std::function<void()>> lane{[&] { order.push_back("clear"); }};
        order.push_back("body");
    }
    CHECK_EQ(order, (std::vector<std::string>{"clear", "body", "clear"}));
}

// clear_now() is the scope's own clear between two requests on one lane (an
// embedding batch's inputs): it adds a call, and does not arm or disarm the
// exits.
TEST(lane_guard_clear_now) {
    Clears c;
    {
        LaneGuard<std::function<void()>> lane = c.guard();
        lane.clear_now();
        CHECK_EQ(c.count(), size_t{2});   // entry + the mid-scope clear
    }
    CHECK_EQ(c.count(), size_t{3});       // and the exit clear
}

// A guard around a scope that returns a value still clears, and the value is the
// body's (the guard is not in the way of a `return f();`).
TEST(lane_guard_does_not_disturb_a_returned_value) {
    int  cleared = 0;
    auto f       = [&]() -> int {
        LaneGuard<std::function<void()>> lane{[&] { ++cleared; }};
        return 41 + 1;
    };
    CHECK_EQ(f(), 42);
    CHECK_EQ(cleared, 2);
}