// The decode lane's argmax-only flag as a scope (src/exec/logits_argmax_scope.h): armed for one decode call,
// cleared on the path out of it - the plain one, an early return and a throw alike. A flag left set is a cost,
// not a wrong value: the row stays readable (llama_get_logits_late), and a caller that does not ask for the
// argmax pays for a fold nobody uses. The setter is the test's own, so no card and no llama context is needed.
//
// The second half is the lever's own scope, the pinned tree's rule (src/logits-argmax-row.h, contrib/llama.cpp
// 0504): the argmax is read from the card for a decode that produced exactly one output row, and only when
// that row is the batch's only one. A speculative verify batch is K+1 rows: it never enters the lever, it
// falls through to the full n_outputs*n_vocab copy - the read the lever exists to remove - and nothing logs
// that. Those cases ask the pinned tree's function itself (not a copy of it), so they hold without a card;
// what no device-free case can show is the device half (a launch, a fold, the pairs read back), which is the
// card row of the switch record.
//
// Red case, compiled and seen failing, then restored: the two row-count terms dropped from the pinned
// tree's rule (`n_outputs == 1 && n_outputs_all == 1` taken out, the flag and n_outputs_prev left) makes
// argmax_row_declines_a_verify_batch and argmax_row_declines_a_row_beside_another fail - a K+1 batch into
// a lever that folds one row. Either term alone still keeps the batch out, which is why the case asks the
// K+1 shape rather than one edit.
#include "exec/logits_argmax_scope.h"

#include "harness.h"

#include <stdexcept>
#include <string>

#ifdef ARCINT_LLAMA_ARGMAX_ROW
#include "logits-argmax-row.h"   // the pinned tree's src/, contrib/llama.cpp 0504: llama_logits_argmax_row
#endif

#ifdef ARCINT_LLAMA_SRC_DIR
#include <fstream>
#include <iterator>
#endif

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

// ---- the lever's one-row rule: llama_logits_argmax_row (on, n_outputs, n_outputs_prev, n_outputs_all) ----

#ifdef ARCINT_LLAMA_ARGMAX_ROW
TEST(argmax_row_takes_the_batch_s_only_row) {
    // one output row, no row before it, no other in the batch: the lever's form
    CHECK_EQ(llama_logits_argmax_row(1, 1, 0, 1), 1);
}

TEST(argmax_row_declines_a_verify_batch) {
    // a speculative verify: K+1 rows in one batch, every one of them sampled. The kernel folds one
    // row, so K >= 1 rows fall back to the full copy; the row count is what takes the lever away.
    for (int k = 1; k <= 8; ++k) {
        CHECK_EQ(llama_logits_argmax_row(1, k + 1, 0, k + 1), 0);
    }
    // and the verify's own shape at a two-token window, named: 2 rows
    CHECK_EQ(llama_logits_argmax_row(1, 2, 0, 2), 0);
}

TEST(argmax_row_declines_a_row_beside_another) {
    // the batch holds a second row: a previous sequence's (n_outputs_prev > 0), or one whose logits
    // are the batch's other output (n_outputs_all > 1). Neither has a form here.
    CHECK_EQ(llama_logits_argmax_row(1, 1, 1, 2), 0);
    CHECK_EQ(llama_logits_argmax_row(1, 1, 0, 2), 0);
    CHECK_EQ(llama_logits_argmax_row(1, 1, 3, 4), 0);
}

TEST(argmax_row_declines_without_the_flag) {
    // the rule does not arm the lever: a caller that never set the flag keeps the row read
    CHECK_EQ(llama_logits_argmax_row(0, 1, 0, 1), 0);
    CHECK_EQ(llama_logits_argmax_row(0, 2, 0, 2), 0);
}

#if defined(ARCINT_LLAMA_ARGMAX_ROW) && defined(ARCINT_LLAMA_SRC_DIR)
TEST(argmax_row_is_the_one_decode_asks) {
    // the rule is not dead code beside the gate: the decode asks this function, and the inline
    // condition it had before (which a widening would have had to find) is gone
    const std::string src_path = std::string(ARCINT_LLAMA_SRC_DIR) + "/src/llama-context.cpp";
    std::ifstream f(src_path);
    CHECK(f.good());
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(src.find("llama_logits_argmax_row(logits_argmax_only, n_outputs, n_outputs_prev, n_outputs_all)") != std::string::npos);
    CHECK(src.find("logits_argmax_only && n_outputs == 1") == std::string::npos);
}
#endif  // ARCINT_LLAMA_ARGMAX_ROW && ARCINT_LLAMA_SRC_DIR
#endif  // ARCINT_LLAMA_ARGMAX_ROW
