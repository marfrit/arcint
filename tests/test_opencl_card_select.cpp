// The OpenCL card selection's pure half (src/exec/opencl_card_select.h): which
// platform and device index a --device word names, and the GGML_OPENCL_DEVICES
// value. The defect this guards: two Battlemage cards on one platform (B60 at
// 0:0, B70 at 0:1), where the old code matched only the platform's first GPU.
// One card per platform (the B60 + A770 pair) still has to resolve.
//
// Every case is RED against the stub (opencl_card_select.cpp returns an error
// for everything), and stays RED under one named one-line mutation of
// pick_cards / ggml_opencl_devices_value:
//   A the GPU ordinal compared the wrong way (`seen == ordinal` ->
//     `seen == ordinal + 1`) -> openclcard_gpu_ordinal_counts_gpus_across_platforms
//   B the name match made exact (`name.find(want) != npos` -> `name == want`)
//     -> openclcard_name_word_matches_one_gpu
//   B2 the non-GPU skip deleted -> openclcard_gpu_ordinal_counts_gpus_across_platforms
//      and openclcard_name_word_matches_one_gpu
//   C the duplicate check deleted -> openclcard_the_same_card_twice_is_refused
//   D a 0-match taken as success (`returned pick with empty error`) ->
//     openclcard_errors_name_the_word_and_candidates
//   E a 2-match resolved to its first (`if (matches.size() == 1)` -> `>= 1`) ->
//     openclcard_errors_name_the_word_and_candidates
//   F an out-of-range GPU.N clamped to the last GPU -> openclcard_gpu_ordinal_out_of_range_is_refused
//   G the GGML value joined with ";" instead of "," ->
//     openclcard_ggml_value_is_the_pick_in_asked_order
//   H the cards written/joined in enumeration order instead of the asked
//     order -> openclcard_ggml_value_is_the_pick_in_asked_order and
//     openclcard_two_cards_keep_the_asked_order
//
// --device CPU (the selection step the llama backend branches on): the CPU
// path picks no card and consults no enumeration, a word that is not the CPU
// still goes through the pick, and a card this host does not have still refuses
// with the pick's own message (never a fallback to the CPU). The default takes
// two shapes, and both are today's: GPU.0 picked on a host with one GPU, and
// the word-for-word choice refusal on a host with more than one, which
// openclcard_default_on_a_two_gpu_host_is_todays_refusal compares as one
// string. RED against the stub: the case asserted a CPU selection and got the
// pick's "no OpenCL GPU matches". One-line mutations: device_is_cpu returning
// false -> the CPU cases fail; select_device enumerating before the CPU check
// -> the counter case fails; a GPU word taken as the CPU path -> the
// un-present-GPU case fails; the refusal text reworded -> the whole-message
// case fails.

#include "exec/opencl_card_select.h"
#include "harness.h"

#include <initializer_list>
#include <string>
#include <vector>

using namespace lgc;

namespace {

ClDeviceDesc dev(int platform, int d, bool gpu, const char* name, uint64_t mem = 0) {
    ClDeviceDesc c;
    c.platform = platform;
    c.device   = d;
    c.gpu      = gpu;
    c.name     = name;
    c.mem_bytes = mem;
    return c;
}

ClDeviceDesc gpu(int platform, int d, const char* name) {
    return dev(platform, d, true, name, (uint64_t)24 << 30);
}
ClDeviceDesc cpu(int platform, int d, const char* name) {
    return dev(platform, d, false, name, (uint64_t)64 << 30);
}

// The new card host: one platform, the B60 then the B70 (device order).
std::vector<ClDeviceDesc> new_host() {
    return {gpu(0, 0, "Intel(R) Arc(TM) Pro B60 Graphics"),
            gpu(0, 1, "Intel(R) Arc(TM) Pro B70 Graphics")};
}

// The B60 + A770 host: one platform a card, as the runtime listed it.
std::vector<ClDeviceDesc> old_host() {
    return {gpu(0, 0, "Intel(R) Arc(TM) Pro B60 Graphics"),
            gpu(1, 0, "Intel(R) Arc(TM) A770 Graphics")};
}

// oneAPI lists a CPU OpenCL device first; it is not a GPU and must never be
// picked, but the GPU ordinal counts GPUs only.
std::vector<ClDeviceDesc> cpu_first_host() {
    return {cpu(0, 0, "Intel(R) Core(TM) i9-13900K CPU"),
            gpu(1, 0, "Intel(R) Arc(TM) Pro B60 Graphics"),
            gpu(1, 1, "Intel(R) Arc(TM) Pro B70 Graphics")};
}

std::vector<std::string> words(std::initializer_list<const char*> w) {
    std::vector<std::string> out;
    for (const char* s : w) out.emplace_back(s);
    return out;
}

bool has(const std::string& s, const char* sub) {
    return s.find(sub) != std::string::npos;
}

// One word resolves to exactly one card, at platform:device, with that name.
void check_one(const std::vector<ClDeviceDesc>& all, const char* want, int platform,
               int d, const char* name) {
    const ClPick r = pick_cards(all, words({want}));
    CHECK_EQ(r.error, std::string());
    if (r.cards.size() != 1) {
        CHECK_EQ(r.cards.size(), 1u);
        return;
    }
    CHECK_EQ(r.cards[0].platform, platform);
    CHECK_EQ(r.cards[0].device, d);
    CHECK_EQ(r.cards[0].name, std::string(name));
    CHECK(r.cards[0].gpu);
}

// A refusal: non-empty error, no cards, and every token named must be in the
// error text (the word, the candidates with their P:D).
void check_refused(const std::vector<ClDeviceDesc>& all,
                   const std::vector<std::string>& wanted,
                   std::initializer_list<const char*> tokens) {
    const ClPick r = pick_cards(all, wanted);
    CHECK(!r.error.empty());
    CHECK(r.cards.empty());
    for (const char* tok : tokens) CHECK(has(r.error, tok));
}

}  // namespace

TEST(openclcard_gpu_ordinal_counts_gpus_across_platforms) {
    // new host: GPU.0 and GPU both name the B60, GPU.1 the B70 on the same platform
    check_one(new_host(), "GPU.0", 0, 0, "Intel(R) Arc(TM) Pro B60 Graphics");
    check_one(new_host(), "GPU", 0, 0, "Intel(R) Arc(TM) Pro B60 Graphics");
    check_one(new_host(), "GPU.1", 0, 1, "Intel(R) Arc(TM) Pro B70 Graphics");
    // old host: the ordinal runs over platforms, one GPU each
    check_one(old_host(), "GPU.0", 0, 0, "Intel(R) Arc(TM) Pro B60 Graphics");
    check_one(old_host(), "GPU.1", 1, 0, "Intel(R) Arc(TM) A770 Graphics");
    // CPU platform first: the CPU is skipped, the B60 is GPU.0 at 1:0
    check_one(cpu_first_host(), "GPU.0", 1, 0, "Intel(R) Arc(TM) Pro B60 Graphics");
    check_one(cpu_first_host(), "GPU.1", 1, 1, "Intel(R) Arc(TM) Pro B70 Graphics");
}

TEST(openclcard_name_word_matches_one_gpu) {
    check_one(new_host(), "B70", 0, 1, "Intel(R) Arc(TM) Pro B70 Graphics");
    check_one(new_host(), "B60", 0, 0, "Intel(R) Arc(TM) Pro B60 Graphics");
    check_one(old_host(), "A770", 1, 0, "Intel(R) Arc(TM) A770 Graphics");
    // the substring crosses the CPU's name too, but only a GPU is a match
    check_one(cpu_first_host(), "B70", 1, 1, "Intel(R) Arc(TM) Pro B70 Graphics");
    check_refused(cpu_first_host(), words({"CPU"}), {"CPU"});
}

TEST(openclcard_two_cards_keep_the_asked_order) {
    const ClPick r = pick_cards(new_host(), words({"B70", "B60"}));
    CHECK_EQ(r.error, std::string());
    if (r.cards.size() != 2) {
        CHECK_EQ(r.cards.size(), 2u);
        return;
    }
    CHECK_EQ(r.cards[0].platform, 0);
    CHECK_EQ(r.cards[0].device, 1);
    CHECK_EQ(r.cards[0].name, std::string("Intel(R) Arc(TM) Pro B70 Graphics"));
    CHECK_EQ(r.cards[1].platform, 0);
    CHECK_EQ(r.cards[1].device, 0);
    CHECK_EQ(r.cards[1].name, std::string("Intel(R) Arc(TM) Pro B60 Graphics"));
}

TEST(openclcard_errors_name_the_word_and_candidates) {
    // no match: the word and the cards that were candidates, with their P:D
    check_refused(new_host(), words({"B80"}), {"B80", "0:0", "0:1"});
    // two matches: the word and both matches, with their P:D
    check_refused(new_host(), words({"Arc"}), {"Arc", "0:0", "0:1"});
}

TEST(openclcard_gpu_ordinal_out_of_range_is_refused) {
    // two GPUs, GPU.2 names a third that is not there
    check_refused(new_host(), words({"GPU.2"}), {"GPU.2"});
    // the CPU platform is not counted: GPU.1 is the last GPU there
    check_refused(cpu_first_host(), words({"GPU.2"}), {"GPU.2"});
}

TEST(openclcard_the_same_card_twice_is_refused) {
    // by name twice
    check_refused(new_host(), words({"B60", "B60"}), {"B60"});
    // two words that resolve to the same card (GPU.0 and B60 are both 0:0)
    check_refused(new_host(), words({"GPU.0", "B60"}), {"0:0"});
    // the same card by its ordinal and its name on the old host
    check_refused(old_host(), words({"GPU.1", "A770"}), {"1:0"});
}

TEST(openclcard_empty_enumeration_is_refused) {
    check_refused(std::vector<ClDeviceDesc>{}, words({"GPU.0"}), {"GPU.0"});
    check_refused(std::vector<ClDeviceDesc>{}, words({"B60"}), {"B60"});
}

TEST(openclcard_ggml_value_is_the_pick_in_asked_order) {
    // one card, and two cards in the order asked
    const std::vector<ClDeviceDesc> b70{new_host()[1]};
    CHECK_EQ(ggml_opencl_devices_value(b70), std::string("0:1"));
    CHECK_EQ(ggml_opencl_devices_value(pick_cards(new_host(), words({"B60", "B70"})).cards),
             std::string("0:0,0:1"));
    CHECK_EQ(ggml_opencl_devices_value(pick_cards(new_host(), words({"B70", "B60"})).cards),
             std::string("0:1,0:0"));
    // one card per platform: the A770 is 1:0
    CHECK_EQ(ggml_opencl_devices_value(pick_cards(old_host(), words({"A770"})).cards),
             std::string("1:0"));
    // the CPU platform is not in the value
    CHECK_EQ(ggml_opencl_devices_value(pick_cards(cpu_first_host(), words({"B70"})).cards),
             std::string("1:1"));
}

// The start refusal for "more than one GPU visible, no card chosen". The
// decision is pure and the device lists are faked here. RED against the stub
// (the function returned an empty string for every input): the refusal cases
// failed. One-line mutation after the fix: change `gpus.size() < 2` to
// `gpus.size() < 3` -- the two-card refusal case fails again.
TEST(openclcard_multi_gpu_refusal_when_the_operator_chose_none) {
    const std::string r = unselected_multi_gpu_refusal(new_host(), /*device_given=*/false,
                                                       /*ze_affinity_set=*/false);
    CHECK(!r.empty());
    // the count, and that no card was chosen
    CHECK(has(r, "2 GPU devices are visible"));
    CHECK(has(r, "no card was chosen"));
    // every visible card named, with its address and its total memory
    CHECK(has(r, "Intel(R) Arc(TM) Pro B60 Graphics"));
    CHECK(has(r, "Intel(R) Arc(TM) Pro B70 Graphics"));
    CHECK(has(r, "0:0"));
    CHECK(has(r, "0:1"));
    CHECK(has(r, "24.0 GiB"));
    // which one GPU.0 is, and its size
    CHECK(has(r, "GPU.0 is 0:0"));
    CHECK(has(r, "GPU.1 is 0:1"));
    // both escapes: --device by index or by name substring, and ZE_AFFINITY_MASK
    CHECK(has(r, "--device"));
    CHECK(has(r, "GPU.N"));
    CHECK(has(r, "device-name substring"));
    CHECK(has(r, "ZE_AFFINITY_MASK"));
    // GGML_OPENCL_DEVICES is not advertised: the loader overwrites it
    CHECK(!has(r, "GGML_OPENCL_DEVICES"));
}

TEST(openclcard_multi_gpu_refusal_is_detected_on_one_platform) {
    // Two Intel cards on one OpenCL platform (0:0 and 0:1) are still two GPUs;
    // counting the devices, not the platforms, is what makes this detected.
    const std::string r = unselected_multi_gpu_refusal(new_host(), false, false);
    CHECK(!r.empty());
}

TEST(openclcard_multi_gpu_refusal_counts_a_two_platform_host) {
    const std::string r = unselected_multi_gpu_refusal(old_host(), false, false);
    CHECK(!r.empty());
    CHECK(has(r, "2 GPU devices are visible"));
}

TEST(openclcard_no_refusal_on_a_single_gpu_host) {
    const std::vector<ClDeviceDesc> one = {gpu(0, 0, "Intel(R) Arc(TM) Pro B60 Graphics")};
    CHECK(unselected_multi_gpu_refusal(one, false, false).empty());
    // and a CPU device does not count as a card
    const std::vector<ClDeviceDesc> cpu_only = {cpu(0, 0, "Intel(R) Core(TM) CPU")};
    CHECK(unselected_multi_gpu_refusal(cpu_only, false, false).empty());
}

TEST(openclcard_no_refusal_when_a_card_or_the_visibility_was_chosen) {
    CHECK(unselected_multi_gpu_refusal(new_host(), true, false).empty());   // --device given
    CHECK(unselected_multi_gpu_refusal(new_host(), false, true).empty());   // ZE_AFFINITY_MASK set
    // GGML_OPENCL_DEVICES is not a choice this decision reads: the loader
    // always replaces it with its own pick.
}

// --device CPU: the word names the CPU path, in any case, and nothing else
TEST(openclcard_cpu_word_is_the_cpu_path) {
    CHECK(device_is_cpu("CPU"));
    CHECK(device_is_cpu("cpu"));
    CHECK(device_is_cpu("Cpu"));
    // every card word stays a card word: the default among them
    CHECK(!device_is_cpu("GPU.0"));
    CHECK(!device_is_cpu("GPU"));
    CHECK(!device_is_cpu("B70"));
    // --device none is not a synonym: refused with the word that runs on the CPU
    const std::string no = device_word_refusal("none");
    CHECK(!no.empty());
    CHECK(has(no, "--device none"));
    CHECK(has(no, "--device CPU"));
    CHECK(device_word_refusal("GPU.0").empty());
    CHECK(device_word_refusal("CPU").empty());
}

// The selection step: a CPU start picks no card and does NOT consult the
// enumeration (the counter stays 0), and the main refusal for an unchosen card
// is not taken -- CPU is a choice, and a two-GPU host must start on it.
TEST(openclcard_cpu_selection_consults_no_enumeration) {
    int enumerated = 0;
    const auto count_host = [&] {
        ++enumerated;
        return new_host();
    };
    const DeviceSelection sel = select_device(words({"CPU"}), count_host, /*device_given=*/true,
                                              /*ze_affinity_set=*/false);
    CHECK_EQ(enumerated, 0);
    CHECK(sel.cpu);
    CHECK(sel.cards.empty());
    CHECK_EQ(sel.error, std::string());
    // the same with no --device bookkeeping at all and a lower-case word: the
    // word decides, not the flag
    const DeviceSelection lower = select_device(words({"cpu"}), count_host, false, false);
    CHECK_EQ(enumerated, 0);
    CHECK(lower.cpu);
    CHECK(lower.cards.empty());
    CHECK_EQ(lower.error, std::string());
    // a CPU word beside a card is refused: CPU is one path, not a card
    const DeviceSelection mixed = select_device(words({"CPU", "GPU.0"}), count_host, true, false);
    CHECK_EQ(enumerated, 0);
    CHECK(!mixed.cpu);
    CHECK(mixed.cards.empty());
    CHECK(has(mixed.error, "--device CPU takes no card"));
}

// The default is unchanged: a word that is not the CPU goes through the pick,
// and the enumeration is consulted for it. "The default" is GPU.0 on a host
// with one GPU; on a host with two, the default without --device is today's
// choice refusal, which is asserted word for word below. The two shapes are
// separate cases because they are two different defaults.
TEST(openclcard_default_word_still_picks_a_card) {
    int enumerated = 0;
    const auto one_gpu = [&] {
        ++enumerated;
        return std::vector<ClDeviceDesc>{gpu(0, 0, "Intel(R) Arc(TM) Pro B60 Graphics")};
    };
    // the default word (GPU.0), with --device given: the card pick
    const DeviceSelection given = select_device(words({"GPU.0"}), one_gpu, true, false);
    CHECK_EQ(enumerated, 1);
    CHECK(!given.cpu);
    CHECK_EQ(given.error, std::string());
    if (given.cards.size() != 1) {
        CHECK_EQ(given.cards.size(), 1u);
        return;
    }
    CHECK_EQ(given.cards[0].platform, 0);
    CHECK_EQ(given.cards[0].device, 0);
    // the same word without --device on a one-GPU host: the same pick, the same
    // decision (the gate on the card path is the multi-GPU choice refusal, not
    // whether a word was given)
    const DeviceSelection dflt = select_device(words({"GPU.0"}), one_gpu, false, false);
    CHECK_EQ(enumerated, 2);
    CHECK(!dflt.cpu);
    CHECK_EQ(dflt.error, std::string());
    CHECK_EQ(dflt.cards.size(), 1u);
    if (dflt.cards.size() == 1) CHECK_EQ(dflt.cards[0].name, given.cards[0].name);
}

// The other default, unchanged word for word: on a host with more than one GPU
// and no --device, the start is refused with exactly the text the card path
// threw before --device CPU existed (exec/opencl_card_select.cpp,
// unselected_multi_gpu_refusal: its wording did not change, so this is the
// whole message and not a substring of it). No card is picked, and the CPU is
// not offered: the CPU path is asked for.
TEST(openclcard_default_on_a_two_gpu_host_is_todays_refusal) {
    const std::string today =
        "2 GPU devices are visible and no card was chosen; refusing to start. The OpenCL enumeration "
        "carries no PCI addresses, so each card is named by its platform:device address, name and total "
        "memory: GPU.0 is 0:0 (Intel(R) Arc(TM) Pro B60 Graphics), 24.0 GiB; GPU.1 is 0:1 (Intel(R) "
        "Arc(TM) Pro B70 Graphics), 24.0 GiB. GPU.0 is the first of these; without a choice the model "
        "loads on GPU.0 alone. Choose a card: pass --device GPU.N or a device-name substring that exactly "
        "one card matches, or set ZE_AFFINITY_MASK to one card.";
    const auto host = [] { return new_host(); };
    const DeviceSelection dflt = select_device(words({"GPU.0"}), host, /*device_given=*/false,
                                               /*ze_affinity_set=*/false);
    CHECK(!dflt.cpu);
    CHECK(dflt.cards.empty());
    CHECK_EQ(dflt.error, today);
    // the two escapes hold, and both still pick GPU.0
    const DeviceSelection given = select_device(words({"GPU.0"}), host, true, false);
    CHECK_EQ(given.error, std::string());
    CHECK_EQ(given.cards.size(), 1u);
    const DeviceSelection masked = select_device(words({"GPU.0"}), host, /*device_given=*/false,
                                                 /*ze_affinity_set=*/true);
    CHECK_EQ(masked.error, std::string());
    CHECK_EQ(masked.cards.size(), 1u);
}

// No silent fallback: a GPU this host does not have refuses with the pick's own
// message, on a two-GPU host and on a host without any OpenCL device
TEST(openclcard_absent_gpu_never_falls_back_to_the_cpu) {
    const auto host = [] { return new_host(); };
    const DeviceSelection r = select_device(words({"GPU.2"}), host, /*device_given=*/true,
                                           /*ze_affinity_set=*/false);
    CHECK(!r.cpu);
    CHECK(r.cards.empty());
    // today's message, shape and words unchanged
    CHECK(has(r.error, "--device GPU.2: no OpenCL GPU matches"));
    CHECK(has(r.error, "the GPUs are"));
    CHECK(has(r.error, "0:0"));
    CHECK(has(r.error, "0:1"));
    // and it does not offer the CPU: the CPU path is asked for, never chosen
    CHECK(!has(r.error, "CPU"));
    // the same on a host whose enumeration is empty (no OpenCL at all)
    const DeviceSelection none = select_device(words({"GPU.0"}), [] { return std::vector<ClDeviceDesc>{}; },
                                               /*device_given=*/true, /*ze_affinity_set=*/false);
    CHECK(!none.cpu);
    CHECK(none.cards.empty());
    CHECK(has(none.error, "--device GPU.0: no OpenCL GPU matches"));
    CHECK(!has(none.error, "CPU"));
    // and a name that matches no card, unchanged
    const DeviceSelection by_name = select_device(words({"B80"}), host, true, false);
    CHECK(!by_name.cpu);
    CHECK(has(by_name.error, "--device B80: no OpenCL GPU matches"));
}

// The main refusal for an unchosen card still runs on the card path (it is the
// selection step's first check now), and a CPU start is the way out of it
TEST(openclcard_selection_keeps_the_unchosen_card_refusal) {
    const auto host = [] { return new_host(); };
    const DeviceSelection r = select_device(words({"GPU.0"}), host, /*device_given=*/false,
                                           /*ze_affinity_set=*/false);
    CHECK(!r.cpu);
    CHECK(r.cards.empty());
    CHECK(has(r.error, "2 GPU devices are visible"));
    CHECK(has(r.error, "no card was chosen"));
    // the CPU start on the same host does not take it
    const DeviceSelection cpu = select_device(words({"CPU"}), host, false, false);
    CHECK_EQ(cpu.error, std::string());
    CHECK(cpu.cpu);
}
