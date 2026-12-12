// ggml-opencl-mem-report.h - the OpenCL device's memory report as pure functions (no cl_ call, no backend
// state), plus the reader that hands them the card's own resident figure.
//
// ggml reports a device's free memory and --fit plans the offload from it. OpenCL has no query for the
// device memory that can still be handed out, so the report was the capacity less a 1 GiB margin. That
// figure ignores everything already resident on the card - another process's buffers, this process's own -
// so the fit plans an offload the device cannot hold and the load dies on a device OOM. While the card
// answers with its device-wide resident figure, the report is the capacity less that figure; while nothing
// answers (a driver without a counter, a missing file, another OS) it is the margin fallback, the figure
// this report carried before.
//
// The reader takes the figure from the first source that answers: the card's own region query
// (ggml-opencl-card-query.h, the xe driver's device-wide used bytes), then a driver counter file, then a
// card's device directory, then the card found by the device's PCI address.
//
// Reader paths are parameters and every one of them is a no-op on a host without the file, so a
// device-free test reads fixture files and a CPU-only host behaves exactly as before.
#ifndef GGML_OPENCL_MEM_REPORT_H
#define GGML_OPENCL_MEM_REPORT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <dirent.h>
#endif

enum ggml_cl_mem_source {
    GGML_CL_MEM_SOURCE_MEASURED = 0,   // the capacity less the card's resident figure
    GGML_CL_MEM_SOURCE_CAPACITY = 1,   // the capacity less the margin: nothing to read
};

struct ggml_cl_mem_report {
    size_t total_bytes;
    size_t free_bytes;
    size_t resident_bytes;             // 0 while the source is the capacity fallback
    enum ggml_cl_mem_source source;
    int    clamped;                    // the resident figure reached the total: free is 0, never negative
};

// the margin the fallback keeps: 1 GiB, the constant the report subtracted before
static inline size_t ggml_cl_mem_margin(void) {
    return ((size_t) 1) << 30;
}

// the fallback report: the capacity less the margin, floored at 0
static inline struct ggml_cl_mem_report ggml_cl_mem_report_capacity(size_t total) {
    const size_t margin = ggml_cl_mem_margin();
    struct ggml_cl_mem_report r;

    r.total_bytes    = total;
    r.free_bytes     = total > margin ? total - margin : 0;
    r.resident_bytes = 0;
    r.source         = GGML_CL_MEM_SOURCE_CAPACITY;
    r.clamped        = 0;
    return r;
}

// the measured report: the capacity less the resident figure. A resident figure at or above the total -
// a card shared with a driver whose allocation the total does not count - clamps free to 0.
static inline struct ggml_cl_mem_report ggml_cl_mem_report_resident(size_t total, size_t resident) {
    struct ggml_cl_mem_report r;

    r.total_bytes    = total;
    r.resident_bytes = resident;
    r.source         = GGML_CL_MEM_SOURCE_MEASURED;
    r.clamped        = resident >= total && total > 0;
    r.free_bytes     = resident < total ? total - resident : 0;
    return r;
}

// the report from a reading: `measured` says whether the resident figure was read, so a measured 0 is an
// idle card (all of it free) and not a missing counter.
static inline struct ggml_cl_mem_report ggml_cl_mem_report_make(size_t total, size_t resident, int measured) {
    return measured ? ggml_cl_mem_report_resident(total, resident) : ggml_cl_mem_report_capacity(total);
}

// "free <n> MiB of <n> MiB, <measured|capacity fallback>", whole MiB truncated, plus the clamp's mark when
// the resident figure reached the total. Returns the length snprintf would write.
static inline int ggml_cl_mem_report_format(char * buf, size_t cap, const struct ggml_cl_mem_report * r) {
    return snprintf(buf, cap, "free %zu MiB of %zu MiB, %s%s",
                    r->free_bytes  >> 20,
                    r->total_bytes >> 20,
                    r->source == GGML_CL_MEM_SOURCE_MEASURED ? "measured" : "capacity fallback",
                    r->clamped ? " (clamped at the capacity)" : "");
}

// One device counter: plain decimal bytes, trailing white space allowed. A missing file, an empty file, a
// unit suffix, trailing text or a value above size_t is a failure (0) and never a silent byte count.
static inline int ggml_cl_mem_read_counter(const char * path, size_t * out) {
    if (path == nullptr || *path == '\0' || out == nullptr) {
        return 0;
    }

    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return 0;
    }
    char line[64];
    const char * got = fgets(line, sizeof(line), f);
    fclose(f);
    if (got == nullptr) {
        return 0;
    }

    char * end = nullptr;
    const unsigned long long n = strtoull(line, &end, 10);
    if (end == line) {
        return 0;
    }
    while (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r') {
        ++end;
    }
    if (*end != '\0') {
        return 0;
    }
#if SIZE_MAX < 0xffffffffffffffffull
    if (n > (unsigned long long) SIZE_MAX) {
        return 0;
    }
#endif
    *out = (size_t) n;
    return 1;
}

// The counters tried inside a card's device directory, in order. amdgpu publishes the device-wide resident
// figure as mem_info_vram_used (a DEVICE_ATTR of amdgpu_vram_mgr.c, bytes). The xe driver that serves the
// Arc cards publishes none under sysfs: xe_tile_sysfs.c has only vram_freq there and the TTM managers'
// used figures sit in debugfs, root only. An xe card's figure comes from the region query instead
// (ggml-opencl-card-query.h); without it that class reports the capacity fallback.
static inline const char * ggml_cl_mem_counter_name(int idx) {
    static const char * const names[] = { "mem_info_vram_used" };
    const int n = (int) (sizeof(names) / sizeof(names[0]));
    return idx >= 0 && idx < n ? names[idx] : nullptr;
}

// every path the reader may look at, and the card query's answer; a null or empty field is "not given"
struct ggml_cl_mem_paths {
    const char * sys_root;   // "/sys" unless overridden
    const char * file;       // one counter file, tried after the card query
    const char * dev_dir;    // one card's device directory
    const char * bdf;        // "0000:06:00.0": the card found by the device's PCI address
    size_t       card_bytes; // the card query's device-wide used figure (ggml-opencl-card-query.h)
    int          card_measured;  // the card query answered; it wins over every file
    const char * card_why;   // the card query's reason, for the log
};

struct ggml_cl_mem_reading {
    size_t       bytes;
    int          measured;
    const char * why;        // a static string, for the log
};

// The card's device directory from the device's PCI address: <sys_root>/bus/pci/devices/<bdf>/drm/card*.
// A PCI function carries at most one card; the first "card" entry wins (renderD* is not a card).
static inline int ggml_cl_mem_card_device_dir(const char * sys_root, const char * bdf, char * out, size_t cap) {
#if defined(__linux__)
    char drm[512];
    snprintf(drm, sizeof(drm), "%s/bus/pci/devices/%s/drm", sys_root, bdf);
    DIR * d = opendir(drm);
    if (d == nullptr) {
        return 0;
    }
    int found = 0;
    while (const struct dirent * e = readdir(d)) {
        if (strncmp(e->d_name, "card", 4) != 0) {
            continue;
        }
        snprintf(out, cap, "%s/%s/device", drm, e->d_name);
        found = 1;
        break;
    }
    closedir(d);
    return found;
#else
    (void) sys_root;
    (void) bdf;
    (void) out;
    (void) cap;
    return 0;
#endif
}

// the first counter of a device directory that reads: 1 and the bytes, else 0
static inline int ggml_cl_mem_read_dir(const char * dir, size_t * out) {
    if (dir == nullptr || *dir == '\0') {
        return 0;
    }
    char path[900];
    for (int i = 0; ; ++i) {
        const char * name = ggml_cl_mem_counter_name(i);
        if (name == nullptr) {
            return 0;
        }
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        if (ggml_cl_mem_read_counter(path, out)) {
            return 1;
        }
    }
}

// The resident figure from the first source that answers: the card's own region query (the driver's
// device-wide used figure), the explicit counter file, the device directory, the card found by the PCI
// address. Nothing answers: measured 0 and bytes 0, so the caller reports the capacity fallback, exactly
// as before this report existed.
static inline struct ggml_cl_mem_reading ggml_cl_mem_read_resident(const struct ggml_cl_mem_paths * p) {
    struct ggml_cl_mem_reading rd;

    rd.bytes    = 0;
    rd.measured = 0;
    rd.why      = "no device counter path";
    if (p == nullptr) {
        return rd;
    }

    if (p->card_measured) {
        rd.bytes    = p->card_bytes;
        rd.measured = 1;
        rd.why      = p->card_why != nullptr && *p->card_why != '\0' ? p->card_why : "the card's region query";
        return rd;
    }
    if (p->card_why != nullptr && *p->card_why != '\0') {
        rd.why = p->card_why;   // no figure, but the log says why
    }

    if (p->file != nullptr && *p->file != '\0') {
        if (ggml_cl_mem_read_counter(p->file, &rd.bytes)) {
            rd.measured = 1;
            rd.why      = "the counter file";
            return rd;
        }
        rd.why = "the counter file does not read";
    }

    if (ggml_cl_mem_read_dir(p->dev_dir, &rd.bytes)) {
        rd.measured = 1;
        rd.why      = "the card's device directory";
        return rd;
    }

    if (p->bdf != nullptr && *p->bdf != '\0') {
        const char * root = p->sys_root != nullptr && *p->sys_root != '\0' ? p->sys_root : "/sys";
        char dir[800];
        if (ggml_cl_mem_card_device_dir(root, p->bdf, dir, sizeof(dir))) {
            if (ggml_cl_mem_read_dir(dir, &rd.bytes)) {
                rd.measured = 1;
                rd.why      = "the card found by the device's PCI address";
                return rd;
            }
            rd.why = "no counter in the card's device directory";
        } else if (p->dev_dir == nullptr) {
            rd.why = "no card on the device's PCI address";
        }
    }

    return rd;
}

// the production paths: the environment overrides win, then the PCI address the device reports
static inline struct ggml_cl_mem_paths ggml_cl_mem_paths_default(const char * bdf) {
    const char * root = getenv("GGML_OPENCL_MEM_SYS_ROOT");
    const char * file = getenv("GGML_OPENCL_MEM_COUNTER_FILE");
    const char * dir  = getenv("GGML_OPENCL_MEM_COUNTER_DIR");
    struct ggml_cl_mem_paths p;

    p.sys_root      = root != nullptr && *root != '\0' ? root : "/sys";
    p.file          = file != nullptr && *file != '\0' ? file : nullptr;
    p.dev_dir       = dir  != nullptr && *dir  != '\0' ? dir  : nullptr;
    p.bdf           = bdf  != nullptr && *bdf  != '\0' ? bdf  : nullptr;
    p.card_bytes    = 0;
    p.card_measured = 0;
    p.card_why      = nullptr;
    return p;
}

// the report the backend hands out: the card's counter where it reads, else the capacity fallback
static inline struct ggml_cl_mem_report ggml_cl_mem_report_read(size_t total, const struct ggml_cl_mem_paths * paths,
                                                               struct ggml_cl_mem_reading * reading) {
    const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(paths);

    if (reading != nullptr) {
        *reading = rd;
    }
    return ggml_cl_mem_report_make(total, rd.bytes, rd.measured);
}

#endif // GGML_OPENCL_MEM_REPORT_H