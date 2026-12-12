// The line a lane prints when a prefix cut is refused (core/prefix_reuse.h): the format a census
// greps, and the two backend sites (generate, the spec path) that print it where the cut is refused.
#include "core/prefix_reuse.h"
#include "harness.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>

using namespace lgc;

TEST(prefix_reuse_the_line_names_the_cached_the_common_the_reason_and_the_reprefilled_tokens) {
    // a recurrent lane held 5000 tokens, shares 3000 with the new 7000-token prompt, the cut is refused
    // and no checkpoint stands: all 7000 are run again
    CHECK(prefix_reuse_refused_line(2, 5000, 3000, true, false, PrefixCheckpoint::none, 0, 7000, 0) ==
          "prefix reuse refused: lane 2, cached 5000 tokens, common prefix 3000, reason seq_rm refused, no checkpoint, "
          "re-prefilled 7000 tokens");
    // a checkpoint at 2048 took it: 7000 - 2048 run again
    CHECK(prefix_reuse_refused_line(0, 5000, 3000, true, false, PrefixCheckpoint::restored, 2048, 7000, 2048) ==
          "prefix reuse refused: lane 0, cached 5000 tokens, common prefix 3000, reason seq_rm refused, checkpoint at 2048, "
          "re-prefilled 4952 tokens");
    CHECK(prefix_reuse_refused_line(1, 10, 4, false, false, PrefixCheckpoint::cut_refused, 0, 12, 0)
              .find("reason swa window trim incomplete, checkpoint cut refused, re-prefilled 12 tokens") != std::string::npos);
    CHECK(prefix_reuse_refused_line(1, 10, 4, true, true, PrefixCheckpoint::none, 0, 12, 0)
              .find("reason speculative seq_rm refused") != std::string::npos);
}

namespace {
std::string backend_source() {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
}  // namespace

TEST(prefix_reuse_both_backend_sites_print_the_line_where_the_cut_is_refused) {
    // The cut is llama.cpp's seq_rm on a recurrent state: a card path, so the cells read the sites.
    // generate(): inside the refusal branch, before the checkpoints after the cut are dropped.
    const std::string src = backend_source();
    CHECK(!src.empty());
    size_t at = 0;
    int    sites = 0;
    while ((at = src.find("prefix_reuse_refused_line(", at)) != std::string::npos) {
        // the line goes out through the logger at warn level, in the call's own statement
        const size_t from = src.rfind("log::warn(\"slot\"", at);
        CHECK(from != std::string::npos && at - from < 40);
        // the call's statement ends, and only closing braces stand between it and the statement that
        // drops the checkpoints past the cut: the print is the last thing the refusal branch does
        const size_t stmt = src.find(".c_str());", at);
        const size_t drop = src.find("drop_ckpts_after_locked(seq, common);", at);
        CHECK(stmt != std::string::npos && drop != std::string::npos && stmt < drop);
        if (stmt != std::string::npos && drop != std::string::npos && stmt < drop) {
            std::string between = src.substr(stmt + 10, drop - stmt - 10);
            between.erase(std::remove_if(between.begin(), between.end(), [](char c) { return std::isspace((unsigned char) c); }),
                          between.end());
            CHECK(!between.empty() && between.find_first_not_of('}') == std::string::npos);
        }
        ++sites;
        at += 10;
    }
    CHECK_EQ(sites, 2);
}
