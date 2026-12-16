// The decode lane's argmax-only flag as a scope (src/exec/logits_argmax_scope.h): armed for one decode call,
// cleared on the path out of it - the plain one, an early return and a throw alike. A flag left set is a cost,
// not a wrong value: the row stays readable (llama_get_logits_late), and a caller that does not ask for the
// argmax pays for a fold nobody uses. The setter is the test's own, so no card and no llama context is needed.
#include "exec/logits_argmax_scope.h"

#include "harness.h"

#include <stdexcept>

namespace {

struct fake_ctx {
    int  calls = 0;
    bool flag  = false;
};

void set_argmax_only(fake_ctx * ctx, bool on) {
    ++ctx->calls;
    ctx->flag = on;
}

using scope = lgc::LogitsArgmaxScope<fake_ctx, set_argmax_only>;

// a decode that throws: the scope's destructor is the only way out
void decode_that_throws(scope & s, fake_ctx & ctx) {
    s.arm();
    ctx.flag = true;   // the decode ran with the flag set
    throw std::runtime_error("decode failed");
}

}  // namespace

TEST(argmax_scope_clears_after_the_decode) {
    fake_ctx ctx;
    {
        scope s(&ctx);
        s.arm();
        CHECK(ctx.flag);
        CHECK_EQ(ctx.calls, 1);
        s.clear();
        CHECK(!ctx.flag);
        CHECK_EQ(ctx.calls, 2);
    }
    CHECK_EQ(ctx.calls, 2);   // the destructor did not set it again
}

TEST(argmax_scope_clears_when_the_decode_throws) {
    fake_ctx ctx;
    try {
        scope s(&ctx);
        decode_that_throws(s, ctx);
        CHECK(false);   // the throw above is the point
    } catch (const std::runtime_error &) {
    }
    CHECK(!ctx.flag);          // the throw path left it cleared
    CHECK_EQ(ctx.calls, 2);    // on, then off
}

TEST(argmax_scope_clears_on_an_early_return) {
    fake_ctx ctx;
    auto decode = [&ctx](bool ok) {
        scope s(&ctx);
        s.arm();
        if (!ok) {
            return false;   // the scope's destructor is the way out, as on the throw path
        }
        s.clear();
        return true;
    };
    CHECK(!decode(false));
    CHECK(!ctx.flag);
    CHECK(decode(true));
    CHECK(!ctx.flag);
    CHECK_EQ(ctx.calls, 4);
}

TEST(argmax_scope_unarmed_sets_nothing) {
    fake_ctx ctx;
    {
        scope s(&ctx);   // hint false: never armed
        CHECK(!ctx.flag);
    }
    CHECK_EQ(ctx.calls, 0);   // not one call: the flag was never the sampler's to touch
}

TEST(argmax_scope_clear_twice_sets_once) {
    fake_ctx ctx;
    scope s(&ctx);
    s.arm();
    s.clear();
    s.clear();
    CHECK_EQ(ctx.calls, 2);
    CHECK(!ctx.flag);
}