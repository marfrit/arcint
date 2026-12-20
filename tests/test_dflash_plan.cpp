// The DFlash2 drafter's prefill plan (src/exec/dflash_plan.h): which of a
// prompt decode's rows are injected, and so whether the target has to extract
// layer inputs for that decode at all. The rows a part keeps are unchanged by
// this file - it is the rule the drafter's inject() and decode_multi() share.
#include "exec/dflash_plan.h"
#include "harness.h"

using namespace lgc;

namespace {

// the decode's own rule: no row to inject means no extraction
bool needs_extraction(const DflashKeep& keep, size_t pos, size_t n, bool all_logits) {
    return dflash_first_row(keep, pos, n, all_logits) < n;
}

}  // namespace

// No plan (a drafter without a sliding window, or before a prefill announced
// one): every row goes in, as the reference injects every prompt row
TEST(dflash_plan_without_a_plan_keeps_every_row) {
    CHECK_EQ(dflash_first_row({}, 4096, 512, false), size_t{0});
    CHECK(needs_extraction({}, 4096, 512, false));
}

// A part inside a planned range starts at its own first row
TEST(dflash_plan_part_inside_a_range_keeps_it_all) {
    const DflashKeep keep{{2048, 2560}};
    CHECK_EQ(dflash_first_row(keep, 2300, 64, false), size_t{0});
    CHECK(needs_extraction(keep, 2300, 64, false));
}

// A part before the plan's first row is dropped whole: the drafter's window
// never reaches it at the next draft
TEST(dflash_plan_part_before_the_plan_is_dropped) {
    const DflashKeep keep{{30208, 32768}};
    CHECK_EQ(dflash_first_row(keep, 0, 2048, false), size_t{2048});
    CHECK(!needs_extraction(keep, 0, 2048, false));
    CHECK_EQ(dflash_first_row(keep, 30000, 208, false), size_t{208});
    CHECK(!needs_extraction(keep, 30000, 208, false));
}

// A range ending where a part starts keeps nothing of it ([from, to) is half
// open), and a range starting at the part's first row keeps all of it
TEST(dflash_plan_range_edges_are_half_open) {
    const DflashKeep ends_at_part{{0, 2048}};
    CHECK_EQ(dflash_first_row(ends_at_part, 2048, 64, false), size_t{64});
    CHECK(!needs_extraction(ends_at_part, 2048, 64, false));
    const DflashKeep starts_at_part{{2048, 4096}};
    CHECK_EQ(dflash_first_row(starts_at_part, 2048, 64, false), size_t{0});
    CHECK(needs_extraction(starts_at_part, 2048, 64, false));
}

// A part the plan reaches in the middle injects its tail from the range's
// start: the rows before stay out
TEST(dflash_plan_part_straddling_a_range_start_keeps_its_tail) {
    const DflashKeep keep{{2048, 4096}};
    CHECK_EQ(dflash_first_row(keep, 2000, 100, false), size_t{48});
    CHECK(needs_extraction(keep, 2000, 100, false));
}

// A part after the plan's last row is dropped whole
TEST(dflash_plan_part_after_the_plan_is_dropped) {
    const DflashKeep keep{{2048, 4096}};
    CHECK_EQ(dflash_first_row(keep, 4096, 32, false), size_t{32});
    CHECK(!needs_extraction(keep, 4096, 32, false));
}

// Two ranges (the window at the last draft and the one before a checkpoint):
// the earlier start inside the part is where the injection starts
TEST(dflash_plan_takes_the_earliest_range_that_reaches_the_part) {
    const DflashKeep keep{{30208, 32768}, {1024, 3072}};   // unsorted, as a checkpoint's range arrives second
    CHECK_EQ(dflash_first_row(keep, 2048, 2048, false), size_t{0});
    CHECK_EQ(dflash_first_row(keep, 512, 2048, false), size_t{512});
    CHECK_EQ(dflash_first_row(keep, 0, 2048, false), size_t{1024});
}

// A verify asks for every token's logits and injects every row, as the
// reference does whatever the prefill's plan said
TEST(dflash_plan_a_verify_keeps_every_row) {
    const DflashKeep keep{{30208, 32768}};
    CHECK_EQ(dflash_first_row(keep, 0, 8, true), size_t{0});
    CHECK(needs_extraction(keep, 0, 8, true));
}

// The prefill the plan exists for: a 32k prompt in 2,048-row decodes keeps
// 2,560 rows at its end, so every decode before that one extracts nothing
TEST(dflash_plan_a_32k_prefill_extracts_only_its_tail) {
    const DflashKeep keep{{32768 - 2560, 32768}};
    int extracting = 0;
    int dropped    = 0;
    for (size_t pos = 0; pos < 32768; pos += 2048) {
        if (needs_extraction(keep, pos, 2048, false)) ++extracting;
        else ++dropped;
    }
    CHECK_EQ(extracting, 2);   // 30720..32768 and the last 512 rows of 28672..30720
    CHECK_EQ(dropped, 14);
    CHECK_EQ(dflash_first_row(keep, 28672, 2048, false), size_t{1536});
}

// Deferred verify injection keeps the anchor plus accepted drafts, clamped to
// the verify batch size; negative counts inject nothing.
TEST(dflash_accepted_rows_keeps_anchor_plus_accepted) {
    CHECK_EQ(dflash_accepted_rows(8, 0), size_t{1});    // anchor only (all drafts rejected)
    CHECK_EQ(dflash_accepted_rows(8, 1), size_t{2});
    CHECK_EQ(dflash_accepted_rows(8, 7), size_t{8});    // all drafts accepted
    CHECK_EQ(dflash_accepted_rows(8, 9), size_t{8});    // clamped to batch size
    CHECK_EQ(dflash_accepted_rows(4, -1), size_t{0});
    CHECK_EQ(dflash_accepted_rows(0, 0), size_t{0});
}

// If seq_rm cuts a sequence before accept() ran, only rows strictly before the
// cut are injected; a cut at or before the batch start drops it entirely.
TEST(dflash_rows_before_trims_to_cut) {
    CHECK_EQ(dflash_rows_before(100, 8, 90), size_t{0});
    CHECK_EQ(dflash_rows_before(100, 8, 100), size_t{0});
    CHECK_EQ(dflash_rows_before(100, 8, 101), size_t{1});
    CHECK_EQ(dflash_rows_before(100, 8, 104), size_t{4});
    CHECK_EQ(dflash_rows_before(100, 8, 108), size_t{8});
    CHECK_EQ(dflash_rows_before(100, 8, 120), size_t{8});
}