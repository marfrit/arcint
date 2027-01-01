#include "exec/opencl_card_select.h"
#include "util/log.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef ARCINT_LLAMA_OPENCL
#include <CL/cl.h>
#endif

namespace lgc {
namespace {

// "P:D (name)" -- the address every message carries, so the operator can put
// it into GGML_OPENCL_DEVICES or read ggml's own log line.
std::string pd(const ClDeviceDesc& d) {
    return std::to_string(d.platform) + ":" + std::to_string(d.device) + " (" + d.name + ")";
}

std::string all_gpus(const std::vector<ClDeviceDesc>& all) {
    std::string s;
    for (const ClDeviceDesc& d : all) {
        if (!d.gpu) continue;
        s += (s.empty() ? "" : ", ") + pd(d);
    }
    return s.empty() ? "none" : s;
}

// GPU or GPU.N: the N-th GPU over every platform, in enumeration order, the
// non-GPU devices of a CPU platform skipped. -1 when the word is not an index.
int gpu_ordinal(const std::string& w, bool* is_index) {
    *is_index = w == "GPU" || (w.rfind("GPU.", 0) == 0 && w.size() > 4);
    if (!*is_index) return -1;
    if (w == "GPU") return 0;
    const std::string n = w.substr(4);
    for (char c : n)
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            *is_index = false;
            return -1;
        }
    return std::atoi(n.c_str());
}

ClPick refuse(std::string e) { return ClPick{{}, std::move(e)}; }

// ASCII case-insensitive equality, so "cpu" and "CPU" are one word
bool iequals(const std::string& a, const char* b) {
    size_t i = 0;
    for (; i < a.size(); ++i, ++b) {
        if (*b == '\0') return false;
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(*b))) return false;
    }
    return *b == '\0';
}

}  // namespace

std::vector<ClDeviceDesc> opencl_enumerate() {
    std::vector<ClDeviceDesc> out;
#ifdef ARCINT_LLAMA_OPENCL
    cl_uint np = 0;
    if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) return out;
    std::vector<cl_platform_id> ps(np);
    if (clGetPlatformIDs(np, ps.data(), nullptr) != CL_SUCCESS) return out;
    for (cl_uint i = 0; i < np; ++i) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> ds(nd);
        if (clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, nd, ds.data(), nullptr) != CL_SUCCESS) continue;
        for (cl_uint j = 0; j < nd; ++j) {
            ClDeviceDesc d;
            d.platform = static_cast<int>(i);
            d.device   = static_cast<int>(j);
            cl_device_type t = 0;
            if (clGetDeviceInfo(ds[j], CL_DEVICE_TYPE, sizeof(t), &t, nullptr) == CL_SUCCESS)
                d.gpu = (t & CL_DEVICE_TYPE_GPU) != 0;
            char name[256] = {};
            if (clGetDeviceInfo(ds[j], CL_DEVICE_NAME, sizeof(name) - 1, name, nullptr) == CL_SUCCESS) d.name = name;
            cl_ulong gm = 0;
            if (clGetDeviceInfo(ds[j], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gm), &gm, nullptr) == CL_SUCCESS)
                d.mem_bytes = static_cast<uint64_t>(gm);
            out.push_back(std::move(d));
        }
    }
#endif
    return out;
}

ClPick pick_cards(const std::vector<ClDeviceDesc>& all, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return refuse("--device: no card named");

    // the GPUs in enumeration order: what GPU.N counts and what a name matches
    std::vector<const ClDeviceDesc*> gpus;
    for (const ClDeviceDesc& d : all)
        if (d.gpu) gpus.push_back(&d);

    ClPick pick;
    for (const std::string& w : wanted) {
        bool is_index = false;
        const int ord = gpu_ordinal(w, &is_index);
        const ClDeviceDesc* hit = nullptr;
        if (is_index) {
            if (ord < 0 || static_cast<size_t>(ord) >= gpus.size())
                return refuse("--device " + w + ": no OpenCL GPU matches; the GPUs are " + all_gpus(all));
            hit = gpus[static_cast<size_t>(ord)];
        } else {
            std::vector<const ClDeviceDesc*> m;
            for (const ClDeviceDesc* d : gpus)
                if (d->name.find(w) != std::string::npos) m.push_back(d);
            if (m.empty()) return refuse("--device " + w + ": no OpenCL GPU matches; the GPUs are " + all_gpus(all));
            if (m.size() > 1) {
                std::string s;
                for (const ClDeviceDesc* d : m) s += (s.empty() ? "" : ", ") + pd(*d);
                return refuse("--device " + w + ": " + std::to_string(m.size()) + " OpenCL GPUs match --device " + w + ": " + s);
            }
            hit = m[0];
        }
        for (const ClDeviceDesc& c : pick.cards)
            if (c.platform == hit->platform && c.device == hit->device)
                return refuse("--device: " + pd(*hit) + " is named twice");
        pick.cards.push_back(*hit);
    }
    return pick;
}

bool device_is_cpu(const std::string& device) { return iequals(device, "cpu"); }

std::string device_word_refusal(const std::string& device) {
    // "none" reads as "no card" for an operator who has not seen this build's
    // word. It is not a card (pick_cards would answer with "no OpenCL GPU
    // matches" over a word the operator meant as a path), and it is not the
    // CPU path either: refused, with the word that runs on the CPU.
    if (iequals(device, "none"))
        return "--device none names no compute path: --device CPU runs llama.cpp's CPU backend "
               "(a card is GPU.0/GPU.N or a device-name substring)";
    return {};
}

DeviceSelection select_device(const std::vector<std::string>& wanted,
                             const std::function<std::vector<ClDeviceDesc>()>& enumerate,
                             bool device_given, bool ze_affinity_set) {
    DeviceSelection sel;
    // A CPU word picks nothing: no enumeration, no OpenCL, no card check. CPU
    // is one path, not a card among two, so a list that holds it is refused.
    size_t n_cpu = 0;
    for (const std::string& w : wanted) n_cpu += device_is_cpu(w) ? 1 : 0;
    if (n_cpu > 0) {
        if (wanted.size() != 1)
            sel.error = "--device CPU takes no card: give CPU alone (a card is GPU.0/GPU.N or a device-name substring)";
        else
            sel.cpu = true;
        return sel;
    }

    const std::vector<ClDeviceDesc> all = enumerate();
    if (const std::string r = unselected_multi_gpu_refusal(all, device_given, ze_affinity_set); !r.empty()) {
        sel.error = r;
        return sel;
    }
    ClPick picked = pick_cards(all, wanted);
    if (!picked.error.empty()) {
        sel.error = std::move(picked.error);
        return sel;
    }
    sel.cards = std::move(picked.cards);
    return sel;
}

std::string ggml_opencl_devices_value(const std::vector<ClDeviceDesc>& cards) {
    std::string s;
    for (const ClDeviceDesc& c : cards)
        s += (s.empty() ? "" : ",") + std::to_string(c.platform) + ":" + std::to_string(c.device);
    return s;
}

std::string unselected_multi_gpu_refusal(const std::vector<ClDeviceDesc>& all, bool device_given,
                                         bool ze_affinity_set) {
    if (device_given || ze_affinity_set) return {};
    // Count GPUs, not platforms: two cards on one platform are two cards.
    std::vector<const ClDeviceDesc*> gpus;
    for (const ClDeviceDesc& d : all)
        if (d.gpu) gpus.push_back(&d);
    if (gpus.size() < 2) return {};
    // Name every visible card. The OpenCL enumeration carries no PCI address,
    // so the platform:device address, the name and the total memory stand in
    // for it; GPU.N is the ordinal --device counts.
    std::string list;
    for (size_t k = 0; k < gpus.size(); ++k) {
        const ClDeviceDesc* d = gpus[k];
        list += (list.empty() ? "" : "; ") +
                log::format("GPU.%zu is %s, %.1f GiB", k, pd(*d).c_str(),
                            static_cast<double>(d->mem_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    // The loader always sets GGML_OPENCL_DEVICES to its own pick (GPU.0 alone
    // without --device), so without a choice the model loads on GPU.0 and the
    // spill goes into system memory the operator cannot see. The start is
    // refused, before any pick or load, over a choice the operator must make.
    return log::format(
        "%zu GPU devices are visible and no card was chosen; refusing to start. "
        "The OpenCL enumeration carries no PCI addresses, so each card is named by its "
        "platform:device address, name and total memory: %s. GPU.0 is the first of these; "
        "without a choice the model loads on GPU.0 alone. Choose a card: pass --device GPU.N "
        "or a device-name substring that exactly one card matches, or set ZE_AFFINITY_MASK "
        "to one card.",
        gpus.size(), list.c_str());
}

}  // namespace lgc
