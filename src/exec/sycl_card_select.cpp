#include "exec/sycl_card_select.h"
#include "exec/opencl_card_select.h"
#include "util/log.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef ARCINT_LLAMA_SYCL
#include <level_zero/ze_api.h>
#endif

namespace lgc {
namespace {

std::string desc_label(const SyclDeviceDesc& d) {
    std::string out = "level_zero:" + std::to_string(d.index) + " (" + d.name;
    if (!d.pci_id.empty()) out += ", pci " + d.pci_id;
    if (!d.pci_bdf.empty()) out += " @ " + d.pci_bdf;
    out += ")";
    return out;
}

std::string all_sycl_gpus(const std::vector<SyclDeviceDesc>& all) {
    std::string s;
    for (const SyclDeviceDesc& d : all) {
        if (!d.gpu) continue;
        s += (s.empty() ? "" : ", ") + desc_label(d);
    }
    return s.empty() ? "none" : s;
}

int gpu_ordinal(const std::string& w, bool* is_index) {
    *is_index = w == "GPU" || (w.rfind("GPU.", 0) == 0 && w.size() > 4);
    if (!*is_index) return -1;
    if (w == "GPU") return 0;
    const std::string n = w.substr(4);
    for (char c : n) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            *is_index = false;
            return -1;
        }
    }
    return std::atoi(n.c_str());
}

// Normalize "8086:E211" or "0x8086:0xe211" -> "8086:e211". Returns "" if not a
// vendor:device hex pair.
std::string normalize_pci_id(const std::string& w) {
    const size_t colon = w.find(':');
    if (colon == std::string::npos || w.find(':', colon + 1) != std::string::npos) return {};
    auto parse_hex4 = [](std::string part) -> std::string {
        if (part.size() >= 2 && part[0] == '0' && (part[1] == 'x' || part[1] == 'X'))
            part = part.substr(2);
        if (part.empty() || part.size() > 4) return {};
        for (char& c : part) {
            if (!std::isxdigit(static_cast<unsigned char>(c))) return {};
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        while (part.size() < 4) part.insert(part.begin(), '0');
        return part;
    };
    const std::string v = parse_hex4(w.substr(0, colon));
    const std::string d = parse_hex4(w.substr(colon + 1));
    if (v.empty() || d.empty()) return {};
    return v + ":" + d;
}

SyclPick refuse(std::string e) { return SyclPick{{}, std::move(e)}; }

}  // namespace

std::vector<SyclDeviceDesc> sycl_enumerate() {
    std::vector<SyclDeviceDesc> out;
#ifdef ARCINT_LLAMA_SYCL
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS &&
        zeInit(0) != ZE_RESULT_SUCCESS) {
        return out;
    }
    uint32_t ndrv = 0;
    if (zeDriverGet(&ndrv, nullptr) != ZE_RESULT_SUCCESS || ndrv == 0) return out;
    std::vector<ze_driver_handle_t> drvs(ndrv);
    if (zeDriverGet(&ndrv, drvs.data()) != ZE_RESULT_SUCCESS) return out;

    int gpu_idx = 0;
    for (uint32_t i = 0; i < ndrv; ++i) {
        uint32_t ndev = 0;
        if (zeDeviceGet(drvs[i], &ndev, nullptr) != ZE_RESULT_SUCCESS || ndev == 0) continue;
        std::vector<ze_device_handle_t> devs(ndev);
        if (zeDeviceGet(drvs[i], &ndev, devs.data()) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t j = 0; j < ndev; ++j) {
            ze_device_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (zeDeviceGetProperties(devs[j], &props) != ZE_RESULT_SUCCESS) continue;

            SyclDeviceDesc d;
            d.gpu = (props.type == ZE_DEVICE_TYPE_GPU);
            if (!d.gpu) continue;
            d.index = gpu_idx++;
            d.name  = props.name;
            if (props.vendorId != 0 || props.deviceId != 0) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "%04x:%04x",
                              static_cast<unsigned>(props.vendorId & 0xffffu),
                              static_cast<unsigned>(props.deviceId & 0xffffu));
                d.pci_id = buf;
            }
            ze_pci_ext_properties_t pci{};
            pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
            if (zeDevicePciGetPropertiesExt(devs[j], &pci) == ZE_RESULT_SUCCESS) {
                char bdf[32];
                std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x",
                              static_cast<unsigned>(pci.address.domain),
                              static_cast<unsigned>(pci.address.bus),
                              static_cast<unsigned>(pci.address.device),
                              static_cast<unsigned>(pci.address.function));
                d.pci_bdf = bdf;
            }
            uint32_t nmem = 0;
            if (zeDeviceGetMemoryProperties(devs[j], &nmem, nullptr) == ZE_RESULT_SUCCESS && nmem > 0) {
                std::vector<ze_device_memory_properties_t> mems(nmem);
                for (auto& m : mems) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                if (zeDeviceGetMemoryProperties(devs[j], &nmem, mems.data()) == ZE_RESULT_SUCCESS) {
                    uint64_t total = 0;
                    for (const auto& m : mems) total += static_cast<uint64_t>(m.totalSize);
                    d.mem_bytes = total;
                }
            }
            out.push_back(std::move(d));
        }
    }
#endif
    return out;
}

SyclPick sycl_pick_cards(const std::vector<SyclDeviceDesc>& all,
                         const std::vector<std::string>& wanted) {
    if (wanted.empty()) return refuse("--device: no card named");

    std::vector<const SyclDeviceDesc*> gpus;
    for (const SyclDeviceDesc& d : all)
        if (d.gpu) gpus.push_back(&d);

    SyclPick pick;
    for (const std::string& w : wanted) {
        bool is_index = false;
        const int ord = gpu_ordinal(w, &is_index);
        const SyclDeviceDesc* hit = nullptr;
        if (is_index) {
            if (ord < 0 || static_cast<size_t>(ord) >= gpus.size())
                return refuse("--device " + w + ": no SYCL GPU matches; the GPUs are " + all_sycl_gpus(all));
            hit = gpus[static_cast<size_t>(ord)];
        } else {
            const std::string want_pci = normalize_pci_id(w);
            std::vector<const SyclDeviceDesc*> m;
            if (!want_pci.empty()) {
                for (const SyclDeviceDesc* d : gpus)
                    if (normalize_pci_id(d->pci_id) == want_pci) m.push_back(d);
            }
            if (m.empty()) {
                for (const SyclDeviceDesc* d : gpus)
                    if (d->name.find(w) != std::string::npos) m.push_back(d);
            }
            if (m.empty())
                return refuse("--device " + w + ": no SYCL GPU matches; the GPUs are " + all_sycl_gpus(all));
            if (m.size() > 1) {
                std::string s;
                for (const SyclDeviceDesc* d : m) s += (s.empty() ? "" : ", ") + desc_label(*d);
                return refuse("--device " + w + ": " + std::to_string(m.size()) +
                              " SYCL GPUs match --device " + w + ": " + s);
            }
            hit = m[0];
        }
        for (const SyclDeviceDesc& c : pick.cards)
            if (c.index == hit->index)
                return refuse("--device: " + desc_label(*hit) + " is named twice");
        pick.cards.push_back(*hit);
    }
    return pick;
}

SyclDeviceSelection sycl_select_device(
    const std::vector<std::string>& wanted,
    const std::function<std::vector<SyclDeviceDesc>()>& enumerate,
    bool device_given, bool ze_affinity_set, bool oneapi_selector_set) {
    SyclDeviceSelection sel;
    size_t n_cpu = 0;
    for (const std::string& w : wanted) n_cpu += device_is_cpu(w) ? 1 : 0;
    if (n_cpu > 0) {
        if (wanted.size() != 1)
            sel.error = "--device CPU takes no card: give CPU alone (a card is GPU.0/GPU.N, PCI ID, or device-name substring)";
        else
            sel.cpu = true;
        return sel;
    }

    const std::vector<SyclDeviceDesc> all = enumerate();
    if (const std::string r = sycl_unselected_multi_gpu_refusal(all, device_given, ze_affinity_set, oneapi_selector_set);
        !r.empty()) {
        sel.error = r;
        return sel;
    }
    SyclPick picked = sycl_pick_cards(all, wanted);
    if (!picked.error.empty()) {
        sel.error = std::move(picked.error);
        return sel;
    }
    sel.cards = std::move(picked.cards);
    return sel;
}

std::string oneapi_device_selector_value(const std::vector<SyclDeviceDesc>& cards) {
    if (cards.empty()) return {};
    std::string s = "level_zero:";
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i > 0) s += ",";
        s += std::to_string(cards[i].index);
    }
    return s;
}

std::string sycl_unselected_multi_gpu_refusal(const std::vector<SyclDeviceDesc>& all,
                                              bool device_given,
                                              bool ze_affinity_set,
                                              bool oneapi_selector_set) {
    if (device_given || ze_affinity_set || oneapi_selector_set) return {};
    std::vector<const SyclDeviceDesc*> gpus;
    for (const SyclDeviceDesc& d : all)
        if (d.gpu) gpus.push_back(&d);
    if (gpus.size() < 2) return {};
    std::string list;
    for (size_t k = 0; k < gpus.size(); ++k) {
        const SyclDeviceDesc* d = gpus[k];
        list += (list.empty() ? "" : "; ") +
                log::format("GPU.%zu is %s, %.1f GiB", k, desc_label(*d).c_str(),
                            static_cast<double>(d->mem_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    return log::format(
        "%zu SYCL GPU devices are visible and no card was chosen; refusing to start. "
        "Visible Level Zero GPUs: %s. GPU.0 is the first of these; without a choice the model "
        "loads on GPU.0 alone. Choose a card: pass --device GPU.N, a PCI ID (e.g. 8086:e211), "
        "or a device-name substring that exactly one card matches, or set ZE_AFFINITY_MASK / "
        "ONEAPI_DEVICE_SELECTOR.",
        gpus.size(), list.c_str());
}

}  // namespace lgc
