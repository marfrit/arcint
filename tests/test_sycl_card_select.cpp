// Pure unit tests for Level Zero / SYCL card selection (src/exec/sycl_card_select.h).
// Covers GPU.N ordinals, PCI vendor:device ID matching (with/without 0x, any case),
// unique name substring matching, multi-GPU explicit-choice refusal, CPU bypass
// without touching enumeration, duplicate refusal, and ONEAPI_DEVICE_SELECTOR output.

#include "exec/sycl_card_select.h"
#include "harness.h"

#include <initializer_list>
#include <string>
#include <vector>

using namespace lgc;

namespace {

SyclDeviceDesc make_gpu(int idx, const char* name, const char* pci_id,
                        const char* bdf, uint64_t mem_gib) {
    SyclDeviceDesc d;
    d.index     = idx;
    d.gpu       = true;
    d.name      = name;
    d.pci_id    = pci_id;
    d.pci_bdf   = bdf;
    d.mem_bytes = mem_gib << 30;
    return d;
}

std::vector<SyclDeviceDesc> b60_b70_host() {
    return {
        make_gpu(0, "Intel(R) Arc(TM) Pro B60 Graphics", "8086:e211", "0000:03:00.0", 24),
        make_gpu(1, "Intel(R) Arc(TM) Pro B70 Graphics", "8086:e223", "0000:08:00.0", 32),
    };
}

std::vector<std::string> words(std::initializer_list<const char*> w) {
    std::vector<std::string> out;
    for (const char* s : w) out.emplace_back(s);
    return out;
}

}  // namespace

TEST(syclcard_gpu_ordinal_and_name_and_pci_id) {
    const auto all = b60_b70_host();

    auto r0 = sycl_pick_cards(all, words({"GPU.0"}));
    CHECK_EQ(r0.error, std::string());
    CHECK_EQ(r0.cards.size(), 1u);
    CHECK_EQ(r0.cards[0].index, 0);
    CHECK_EQ(oneapi_device_selector_value(r0.cards), std::string("level_zero:0"));

    auto r1 = sycl_pick_cards(all, words({"B70"}));
    CHECK_EQ(r1.error, std::string());
    CHECK_EQ(r1.cards.size(), 1u);
    CHECK_EQ(r1.cards[0].index, 1);
    CHECK_EQ(oneapi_device_selector_value(r1.cards), std::string("level_zero:1"));

    // PCI ID matching: lowercase, uppercase, and 0x-prefixed
    for (const char* pci : {"8086:e211", "8086:E211", "0x8086:0xe211"}) {
        auto rp = sycl_pick_cards(all, words({pci}));
        CHECK_EQ(rp.error, std::string());
        CHECK_EQ(rp.cards.size(), 1u);
        CHECK_EQ(rp.cards[0].index, 0);
    }

    // Two cards preserve asked order (B70 first, B60 second)
    auto r2 = sycl_pick_cards(all, words({"8086:e223", "B60"}));
    CHECK_EQ(r2.error, std::string());
    CHECK_EQ(r2.cards.size(), 2u);
    CHECK_EQ(r2.cards[0].index, 1);
    CHECK_EQ(r2.cards[1].index, 0);
    CHECK_EQ(oneapi_device_selector_value(r2.cards), std::string("level_zero:1,0"));
}

TEST(syclcard_refusals_duplicate_ambiguous_missing) {
    const auto all = b60_b70_host();

    auto dup = sycl_pick_cards(all, words({"B60", "8086:e211"}));
    CHECK(!dup.error.empty());
    CHECK(dup.error.find("named twice") != std::string::npos);

    auto amb = sycl_pick_cards(all, words({"Arc(TM) Pro"}));
    CHECK(!amb.error.empty());
    CHECK(amb.error.find("2 SYCL GPUs match") != std::string::npos);

    auto oob = sycl_pick_cards(all, words({"GPU.2"}));
    CHECK(!oob.error.empty());
    CHECK(oob.error.find("8086:e211") != std::string::npos);
    CHECK(oob.error.find("8086:e223") != std::string::npos);

    auto miss = sycl_pick_cards(all, words({"A770"}));
    CHECK(!miss.error.empty());
    CHECK(miss.error.find("no SYCL GPU matches") != std::string::npos);
}

TEST(syclcard_cpu_skips_enumeration_and_multi_gpu_refuses_without_choice) {
    int enum_calls = 0;
    auto fake_enum = [&]() {
        ++enum_calls;
        return b60_b70_host();
    };

    // CPU never touches Level Zero enumeration
    auto cpu_sel = sycl_select_device(words({"CPU"}), fake_enum, true, false, false);
    CHECK_EQ(cpu_sel.error, std::string());
    CHECK(cpu_sel.cpu);
    CHECK_EQ(enum_calls, 0);

    // CPU mixed with card is refused
    auto bad_cpu = sycl_select_device(words({"CPU", "B60"}), fake_enum, true, false, false);
    CHECK(!bad_cpu.error.empty());
    CHECK_EQ(enum_calls, 0);

    // Two GPUs with no explicit choice refuses and lists PCI IDs
    auto no_choice = sycl_select_device(words({"GPU.0"}), fake_enum, false, false, false);
    CHECK(!no_choice.error.empty());
    CHECK(no_choice.error.find("8086:e211") != std::string::npos);
    CHECK(no_choice.error.find("8086:e223") != std::string::npos);
    CHECK_EQ(enum_calls, 1);

    // Explicit --device or ZE_AFFINITY_MASK or ONEAPI_DEVICE_SELECTOR allows selection
    auto explicit_sel = sycl_select_device(words({"B60"}), fake_enum, true, false, false);
    CHECK_EQ(explicit_sel.error, std::string());
    CHECK_EQ(explicit_sel.cards.size(), 1u);
    CHECK_EQ(explicit_sel.cards[0].index, 0);
}
