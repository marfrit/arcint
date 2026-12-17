#pragma once

// The card selection behind --device, and the GGML_OPENCL_DEVICES value it
// produces. One OpenCL platform may hold several cards (the B60 and the B70 on
// one platform), so the selection is by device, not by platform.
//
// opencl_enumerate() is the one function that calls OpenCL: every device in
// enumeration order -- platform order, then the platform's devices, every type,
// numbered as GGML_OPENCL_DEVICES numbers them ("P:D", contrib/llama.cpp patch
// 0023). With ZE_AFFINITY_MASK set the runtime hides the masked cards, so the
// enumeration is already the visible set.
//
// pick_cards() and ggml_opencl_devices_value() are pure: no OpenCL, no
// environment, for the device-free unit tests.
//
// --device CPU names no card: the compute path is llama.cpp's CPU backend,
// which is always registered, so the enumeration is not consulted and no pick
// is made. It is a choice of its own -- never a fallback for a card that is
// not there: a card word this host does not have refuses, unchanged.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lgc {

struct ClDeviceDesc {
    int         platform = -1;
    int         device   = -1;
    bool        gpu      = false;
    std::string name;
    uint64_t    mem_bytes = 0;   // CL_DEVICE_GLOBAL_MEM_SIZE: the card's total, not its free memory
};

// cards empty and error non-empty: the start is refused. Otherwise error is
// empty and cards holds the picked cards in the order the words were given.
struct ClPick {
    std::vector<ClDeviceDesc> cards;
    std::string               error;
};

// every OpenCL device in enumeration order (platform order, then the platform's
// devices, every type, numbered as GGML_OPENCL_DEVICES numbers them)
std::vector<ClDeviceDesc> opencl_enumerate();

// pure: no OpenCL, no environment
ClPick pick_cards(const std::vector<ClDeviceDesc>& all, const std::vector<std::string>& wanted);

// whether the --device word names the CPU path (CPU, any case). Pure.
bool device_is_cpu(const std::string& device);

// The words that name no card and no compute path, refused together with the
// word that does: "none" is what people write for the CPU path, and it is not
// a synonym of it here. Empty when the word is accepted (a card word is
// checked against the enumeration, not here). Pure.
std::string device_word_refusal(const std::string& device);

// What a --device start selects. cpu: no card, no enumeration (cards empty).
// Otherwise cards holds the pick in the order the words were given; error
// non-empty means the start is refused, cards is then empty.
struct DeviceSelection {
    bool                      cpu = false;
    std::vector<ClDeviceDesc> cards;
    std::string               error;
};

// The selection step the llama backend's constructor branches on, pure apart
// from the enumeration it is handed: on the CPU path `enumerate` is never
// called (a start on the CPU touches no OpenCL at all). Otherwise the start
// refusal for an unchosen card on a multi-GPU host, then the pick, unchanged.
DeviceSelection select_device(const std::vector<std::string>& wanted,
                             const std::function<std::vector<ClDeviceDesc>()>& enumerate,
                             bool device_given, bool ze_affinity_set);

// "P:D[,P:D]" in card order
std::string ggml_opencl_devices_value(const std::vector<ClDeviceDesc>& cards);

// The start refusal for a host with more than one visible GPU where the
// operator chose none: "" when the host has one GPU or a choice was made
// (--device given, ZE_AFFINITY_MASK set); otherwise the text that names every
// visible card, says which one GPU.0 is, and gives both escapes. The loader
// throws it: without a choice the model loads on GPU.0 alone and spills off
// the card into system memory. Pure: the device list is faked in the unit
// tests; the two "was it chosen" flags are read by the caller.
// GGML_OPENCL_DEVICES is not one of them: the loader always overwrites it
// with this build's own pick.
std::string unselected_multi_gpu_refusal(const std::vector<ClDeviceDesc>& all, bool device_given,
                                         bool ze_affinity_set);

}  // namespace lgc
