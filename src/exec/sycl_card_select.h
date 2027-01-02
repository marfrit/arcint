#pragma once

// Level Zero / SYCL card selection behind --device, and the
// ONEAPI_DEVICE_SELECTOR value it produces.
//
// sycl_enumerate() is the one function that calls Level Zero (zeInit /
// zeDriverGet / zeDeviceGet): every GPU device in Level Zero enumeration order,
// carrying its device index, name, PCI vendor:device ID ("8086:e211"), PCI BDF
// when available, and total device memory. With ZE_AFFINITY_MASK set, Level
// Zero hides the masked cards so the enumeration is already the visible set.
//
// sycl_pick_cards(), sycl_select_device(), oneapi_device_selector_value(), and
// sycl_unselected_multi_gpu_refusal() are pure: no Level Zero, no environment,
// for the device-free unit tests.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lgc {

struct SyclDeviceDesc {
    int         index     = -1;   // Level Zero GPU ordinal (level_zero:<index>)
    bool        gpu       = false;
    std::string name;             // ze_device_properties_t::name
    std::string pci_id;           // lowercase "vvvv:dddd" (e.g. "8086:e211"), empty if unavailable
    std::string pci_bdf;          // "dddd:bb:dd.f" if zeDevicePciGetPropertiesExt succeeds
    uint64_t    mem_bytes = 0;    // sum of ze_device_memory_properties_t::totalSize
};

struct SyclPick {
    std::vector<SyclDeviceDesc> cards;
    std::string                 error;
};

struct SyclDeviceSelection {
    bool                        cpu = false;
    std::vector<SyclDeviceDesc> cards;
    std::string                 error;
};

// Every Level Zero device in enumeration order (0..N-1). Empty when built
// without ARCINT_LLAMA_SYCL or when no Level Zero driver/device is visible.
std::vector<SyclDeviceDesc> sycl_enumerate();

// Pure: pick cards by GPU / GPU.N ordinal, PCI ID ("8086:e211", optional 0x
// prefixes, case-insensitive), or unique device-name substring.
SyclPick sycl_pick_cards(const std::vector<SyclDeviceDesc>& all,
                         const std::vector<std::string>& wanted);

// Pure apart from `enumerate`: CPU skips enumeration; otherwise enforces
// multi-GPU explicit choice and runs sycl_pick_cards().
SyclDeviceSelection sycl_select_device(
    const std::vector<std::string>& wanted,
    const std::function<std::vector<SyclDeviceDesc>()>& enumerate,
    bool device_given, bool ze_affinity_set, bool oneapi_selector_set = false);

// "level_zero:0" or "level_zero:0,1" in asked card order.
std::string oneapi_device_selector_value(const std::vector<SyclDeviceDesc>& cards);

// Start refusal on a multi-GPU host when no card choice was given.
std::string sycl_unselected_multi_gpu_refusal(const std::vector<SyclDeviceDesc>& all,
                                              bool device_given,
                                              bool ze_affinity_set,
                                              bool oneapi_selector_set = false);

}  // namespace lgc
