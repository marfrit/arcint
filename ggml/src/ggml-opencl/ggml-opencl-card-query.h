#pragma once

// The card's own state, as plain data: the process's xe clients from /proc/self/fdinfo and the
// kernel's device-wide VRAM figure, DRM_XE_DEVICE_QUERY_MEM_REGIONS on one of that device's render
// fds. ggml's OpenCL backend reads the figure for its memory report (the free-memory number --fit
// plans from), the prefill-slot loan reads it to decide a lend, and arcint's device-free test
// exercises the same functions on fake fdinfo directories and a fake reply.
//
// No llama type and no cl_ call: ggml.h is not needed, the standard library and POSIX are. The
// scan's directory and the fd are arguments, so a device-free test injects both.

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>
#include <sys/ioctl.h>   // DRM_XE_DEVICE_QUERY_MEM_REGIONS on the xe render fd

#if __has_include(<drm/xe_drm.h>)
#include <drm/xe_drm.h>
#define GGML_CARD_HAVE_XE_QUERY 1
#else
#define GGML_CARD_HAVE_XE_QUERY 0
#endif

namespace ggml_card {

// The process's own residency, read from /proc/self/fdinfo: the xe driver reports the process's
// device-resident bytes there as `drm-resident-vram0`, per DRM client (`drm-client-id`) and device
// (`drm-pdev`). Several render fds of one client repeat the same numbers, so the scan keeps one entry
// a client id. The OpenCL runtime opens TWO clients on one card in one process, so a card's figure is
// the SUM over every distinct client id whose drm-pdev matches the device -- do not pick one client.
struct FdinfoClient {
    long long   client_id = -1;
    int         fd        = -1;    // the render fd, for the kernel's region query
    std::string pdev;              // drm-pdev, "domain:bus:device.function"
    size_t      vram0     = 0;     // drm-resident-vram0 in bytes
    size_t      gtt       = 0;     // drm-resident-gtt in bytes (the eviction guard's baseline)
};

struct FdinfoScan {
    std::vector<FdinfoClient> clients;
    size_t entries = 0;            // xe entries read
    size_t deduped = 0;            // extra fds of a client already counted
};

// One fdinfo value: "<n> KiB" (the driver's unit), also MiB, GiB, TiB or B. An unreadable value is 0,
// never a silent byte count.
inline size_t fdinfo_parse_bytes(const char * v) {
    if (v == nullptr) return 0;
    char * end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v) return 0;
    while (*end == ' ' || *end == '\t') ++end;
    size_t shift = 0;
    if      (std::strncmp(end, "KiB", 3) == 0) shift = 10;
    else if (std::strncmp(end, "MiB", 3) == 0) shift = 20;
    else if (std::strncmp(end, "GiB", 3) == 0) shift = 30;
    else if (std::strncmp(end, "TiB", 3) == 0) shift = 40;
    else if (*end == 'B')                      shift = 0;
    else                                       shift = 0;
    if (shift != 0 && n > (SIZE_MAX >> shift)) return SIZE_MAX;
    return (size_t) n << shift;
}

// A xe client's entry: drm-driver xe, a drm-client-id and drm-resident-vram0. Other drivers' fdinfo
// (i915, amdgpu) is not this figure; it is skipped.
inline bool fdinfo_parse_file(const char * path, FdinfoClient & out) {
    std::FILE * f = std::fopen(path, "r");
    if (f == nullptr) return false;
    std::string driver, pdev;
    long long   cid = -1;
    size_t      vram0 = 0, gtt = 0;
    bool        has_cid = false, has_vram = false;
    char        line[512];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        char * colon = std::strchr(line, ':');
        if (colon == nullptr) continue;
        *colon = '\0';
        char * val = colon + 1;
        while (*val == ' ' || *val == '\t') ++val;
        char * e = val + std::strlen(val);
        while (e > val && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) --e;
        *e = '\0';
        if      (std::strcmp(line, "drm-driver") == 0)        driver = val;
        else if (std::strcmp(line, "drm-pdev") == 0)          pdev = val;
        else if (std::strcmp(line, "drm-client-id") == 0)   { cid = std::atoll(val); has_cid = true; }
        else if (std::strcmp(line, "drm-resident-vram0") == 0) { vram0 = fdinfo_parse_bytes(val); has_vram = true; }
        else if (std::strcmp(line, "drm-resident-gtt") == 0)   { gtt   = fdinfo_parse_bytes(val); }
    }
    std::fclose(f);
    if (driver != "xe" || !has_cid || !has_vram) return false;
    out.client_id = cid;
    out.pdev      = pdev;
    out.vram0     = vram0;
    out.gtt       = gtt;
    return true;
}

// The directory's xe entries, one a client id (two render fds of one client report the same residency;
// summing them would double it). `dir` is injectable so a device-free test can read a fake fdinfo
// directory; production passes /proc/self/fdinfo.
inline void scan_fdinfo(const char * dir, FdinfoScan & scan) {
    scan.clients.clear();
    scan.entries = 0;
    scan.deduped = 0;
    DIR * d = opendir(dir);
    if (d == nullptr) return;
    while (const dirent * e = readdir(d)) {
        char * end = nullptr;
        const long fd = std::strtol(e->d_name, &end, 10);
        if (end == e->d_name || *end != '\0' || fd < 0) continue;
        const std::string path = std::string(dir) + "/" + e->d_name;
        FdinfoClient c;
        if (!fdinfo_parse_file(path.c_str(), c)) continue;
        c.fd = (int) fd;   // /proc/self/fdinfo's entry name is the fd (the query's handle)
        ++scan.entries;
        bool merged = false;
        for (FdinfoClient & k : scan.clients) {
            if (k.client_id != c.client_id) continue;
            k.vram0 = std::max(k.vram0, c.vram0);
            k.gtt   = std::max(k.gtt,   c.gtt);
            if (k.pdev.empty()) k.pdev = c.pdev;
            ++scan.deduped;
            merged = true;
            break;
        }
        if (!merged) scan.clients.push_back(c);
    }
    closedir(d);
}

// This device's figure: the SUM over the distinct client ids whose drm-pdev is the device's (the
// OpenCL device's CL_DEVICE_PCI_BUS_INFO_KHR, "domain:bus:device.function"). Two clients on one pdev
// are two terms, not a conflict; dedupe is by client id alone (the scan's job). The ioctl is
// device-wide, so ANY render fd of that pdev answers it. One xe client is trivial; several with no
// device pdev are the fallback, with a WARN.
struct FdinfoAgg {
    size_t      vram0   = 0;   // the sum over the device's clients
    size_t      gtt     = 0;   // the sum over the device's clients (the guard's baseline)
    int         fd      = -1;  // any render fd of the device's pdev, for the region query
    int         clients = 0;   // distinct client ids summed
    bool        measured = false;
    const char * why    = nullptr;
};

inline FdinfoAgg sum_fdinfo(const FdinfoScan & scan, const char * pdev) {
    FdinfoAgg a;
    if (scan.clients.empty()) {
        a.why = "no xe client in the process's fdinfo";
        return a;
    }
    if (pdev == nullptr || *pdev == '\0') {
        if (scan.clients.size() == 1) {
            a.vram0    = scan.clients.front().vram0;
            a.gtt      = scan.clients.front().gtt;
            a.fd       = scan.clients.front().fd;
            a.clients  = 1;
            a.measured = true;
            a.why      = "one xe client";
        } else {
            a.why = "several xe clients and the OpenCL device reports no drm-pdev";
        }
        return a;
    }
    for (const FdinfoClient & c : scan.clients) {
        if (c.pdev.empty() || c.pdev != pdev) continue;
        a.vram0 += c.vram0;
        a.gtt   += c.gtt;
        if (a.fd < 0 || c.fd < a.fd) a.fd = c.fd;   // any fd of the pdev: the query is device-wide
        ++a.clients;
    }
    if (a.clients == 0) {
        a.why = "no xe client on the device's drm-pdev";
        return a;
    }
    a.measured = true;
    a.why = a.clients == 1 ? "drm-pdev match" : "the device's drm-pdev clients summed";
    return a;
}

// The xe query's regions as plain data (one mem_class, its total and used). Kept outside the driver
// structs so a device-free test feeds the same rule a fake reply.
struct XeRegion {
    uint16_t mem_class = 0;
    uint64_t total     = 0;
    uint64_t used      = 0;
};
constexpr uint16_t kXeVramClass = 1;   // DRM_XE_MEM_REGION_CLASS_VRAM

// Sum only VRAM regions. A reply with no VRAM region is a failed query (the rule has no figure),
// never a zero total that would pass every check.
inline bool vram_from_regions(const std::vector<XeRegion> & regions, size_t & total, size_t & used) {
    total = 0;
    used  = 0;
    bool any = false;
    for (const XeRegion & r : regions) {
        if (r.mem_class != kXeVramClass) continue;
        any = true;
        if (r.total > SIZE_MAX - total || r.used > SIZE_MAX - used) {
            total = used = SIZE_MAX;
            return true;
        }
        total += (size_t) r.total;
        used  += (size_t) r.used;
    }
    return any;
}

// Whether the kernel's used/total pair is a figure at all. used == 0 with a total above it is the
// perfmon-less kernel's placeholder (the `if (perfmon_capable())` around used in older trees), not an
// empty card: a zero-margin rule would then fit anything. No total, or a total of 0, is no figure.
inline bool query_is_a_figure(size_t used, size_t total) {
    return total > 0 && used > 0;
}

struct CardQuery {
    bool        ok    = false;
    size_t      total = 0;
    size_t      used  = 0;
    std::string why;   // own storage, so a copied query keeps its reason
};

// A failed ioctl's reason with errno: "<what>: <strerror> (errno <n>)". A bare reason can hide ENOTTY,
// EPERM or EINVAL, which ask different next steps.
inline std::string card_why_errno(const char * what, int err) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s: %s (errno %d)", what, std::strerror(err), err);
    return std::string(buf);
}

// The kernel's device-wide figure, DRM_XE_DEVICE_QUERY_MEM_REGIONS on this process's xe render fd.
// `used` is the driver's ttm_resource_manager_usage: every client and the kernel's own VRAM objects,
// not a process's residency. `size == 0` asks the driver for the reply's size, then the same buffer is
// filled; a failed ioctl or a reply without VRAM is not a figure. No perfmon capability is required on
// the served driver.
inline CardQuery xe_query_card(int fd) {
    CardQuery q;
#if GGML_CARD_HAVE_XE_QUERY
    if (fd < 0) {
        q.why = "no xe render fd";
    } else {
        struct drm_xe_device_query dq = {};
        dq.query = DRM_XE_DEVICE_QUERY_MEM_REGIONS;
        dq.size  = 0;
        if (ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &dq) < 0) {
            q.why = card_why_errno("DRM_XE_DEVICE_QUERY_MEM_REGIONS size probe failed", errno);
        } else if (dq.size < sizeof(struct drm_xe_query_mem_regions)) {
            q.why = "DRM_XE_DEVICE_QUERY_MEM_REGIONS reply is too small";
        } else {
            std::vector<char> buf(dq.size);
            dq.data = (uintptr_t) buf.data();
            if (ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &dq) < 0) {
                q.why = card_why_errno("DRM_XE_DEVICE_QUERY_MEM_REGIONS read failed", errno);
            } else {
                const auto * mr = reinterpret_cast<const struct drm_xe_query_mem_regions *>(buf.data());
                const size_t need = sizeof(struct drm_xe_query_mem_regions) +
                                    (size_t) mr->num_mem_regions * sizeof(struct drm_xe_mem_region);
                if (need > buf.size()) {
                    q.why = "DRM_XE_DEVICE_QUERY_MEM_REGIONS reply is truncated";
                } else {
                    std::vector<XeRegion> rs;
                    rs.reserve(mr->num_mem_regions);
                    for (uint32_t i = 0; i < mr->num_mem_regions; ++i) {
                        const struct drm_xe_mem_region & r = mr->mem_regions[i];
                        rs.push_back(XeRegion{ r.mem_class, r.total_size, r.used });
                    }
                    if (vram_from_regions(rs, q.total, q.used)) {
                        q.ok = true;
                        if (!query_is_a_figure(q.used, q.total)) {
                            q.ok = false;
                            char b[192];
                            std::snprintf(b, sizeof(b), "DRM_XE_DEVICE_QUERY_MEM_REGIONS reports used 0 with a total of %zu bytes: "
                                          "the kernel's used is not a figure (no CAP_PERFMON)", q.total);
                            q.why = b;
                        }
                    } else {
                        q.why = "the query has no VRAM region";
                    }
                }
            }
        }
    }
#else
    (void) fd;
    q.why = "no drm/xe_drm.h at build";
#endif
    return q;
}

// The card's device-wide figure through the process's own render fd: the fdinfo scan finds a render
// fd of the device's pdev (`pdev` is the OpenCL device's PCI address), the query answers for the whole
// card. `dir` is injectable (a fixture directory); production passes /proc/self/fdinfo. `ok == false`
// with `why` set is not a figure: the caller takes its next source.
inline CardQuery card_used(const char * pdev, const char * dir = "/proc/self/fdinfo") {
    FdinfoScan scan;
    scan_fdinfo(dir, scan);
    const FdinfoAgg agg = sum_fdinfo(scan, pdev);
    CardQuery q = xe_query_card(agg.fd);
    if (!q.ok) {
        q.why = agg.why != nullptr ? std::string(agg.why) + "; " + q.why : q.why;
    }
    return q;
}

} // namespace ggml_card