// the OpenCL device's memory report - the pure rule of ggml-opencl-mem-report.h and its reader on
// fixture files. Device-free: it includes the header and the standard library only, names no device and
// reads no real /sys entry (every path is a fixture in a temporary directory).
//
// The groups: `measured` is the report while the card's resident figure reads (the capacity less it, an
// idle card all free, the clamp at the capacity, no negative free); `capacity` is the fallback the report
// carried before this header (the capacity less the 1 GiB margin, floored at 0) and is what every
// unreadable path yields; `mib` is the exact rendering; `reader` is the card query's answer first, then
// the counter file, the device directory and the card found by the device's PCI address, each with its
// missing and its broken fixture; `card` is the fdinfo scan on fixture directories; and `wiring` is the
// backend's own text - it includes both headers and hands the report out.
//
// Today's rule proves itself red: a build configured with -DGGML_TEST_MEM_REPORT_RED (the cell's red
// form) also asserts the capacity less the margin, whatever is resident, against
// ggml_cl_mem_report_make(total, resident, measured = 1). On this header that fails; it would pass only
// while make() ignores the reading. The default build carries no such check and is green.
#include "ggml-opencl-card-query.h"
#include "ggml-opencl-mem-report.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: opencl mem report "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static const size_t MiB = (size_t) 1024 * 1024;
static const size_t GiB = (size_t) 1024 * 1024 * 1024;

// the report through the one entry the backend uses
static struct ggml_cl_mem_report make(size_t total, size_t resident, int measured) {
    return ggml_cl_mem_report_make(total, resident, measured);
}

// the paths from `ggml_cl_mem_paths_default`, with the four lookups given and the card figure unset
static struct ggml_cl_mem_paths paths_of(const char * sys_root, const char * file, const char * dev_dir, const char * bdf) {
    struct ggml_cl_mem_paths p = {};
    p.sys_root = sys_root;
    p.file     = file;
    p.dev_dir  = dev_dir;
    p.bdf      = bdf;
    return p;
}

static const char * fmt(const struct ggml_cl_mem_report * r) {
    static char buf[256];
    ggml_cl_mem_report_format(buf, sizeof(buf), r);
    return buf;
}

// ---------------------------------------------------------------------------------------------
// the measured report: the capacity less the card's resident figure

static void test_measured(void) {
    const struct ggml_cl_mem_report r = make(36 * GiB, 24 * GiB, 1);

    CHECK(r.total_bytes == 36 * GiB,                  "measured total %zu", r.total_bytes);
    CHECK(r.resident_bytes == 24 * GiB,               "measured resident %zu", r.resident_bytes);
    CHECK(r.free_bytes == 12 * GiB,                   "measured free %zu, want %zu", r.free_bytes, (size_t) (12 * GiB));
    CHECK(r.source == GGML_CL_MEM_SOURCE_MEASURED,    "measured source %d", (int) r.source);
    CHECK(r.clamped == 0,                             "measured clamp %d", r.clamped);
    CHECK(std::strcmp(fmt(&r), "free 12288 MiB of 36864 MiB, measured") == 0, "measured text '%s'", fmt(&r));

    // an idle card: a measured 0 is all of it free, not a missing counter
    const struct ggml_cl_mem_report idle = make(36 * GiB, 0, 1);
    CHECK(idle.free_bytes == 36 * GiB,                "idle free %zu", idle.free_bytes);
    CHECK(idle.source == GGML_CL_MEM_SOURCE_MEASURED, "idle source %d", (int) idle.source);

    // a card holding a little more than the margin: the figure is still measured
    const struct ggml_cl_mem_report tight = make(36 * GiB, 35 * GiB, 1);
    CHECK(tight.free_bytes == 1 * GiB,                "tight free %zu", tight.free_bytes);
}

// ---------------------------------------------------------------------------------------------
// the fallback: today's figure, the capacity less the 1 GiB margin, floored at 0

static void test_capacity(void) {
    CHECK(ggml_cl_mem_margin() == GiB, "margin %zu", ggml_cl_mem_margin());

    const struct ggml_cl_mem_report r = make(36 * GiB, 0, 0);
    CHECK(r.source == GGML_CL_MEM_SOURCE_CAPACITY,    "capacity source %d", (int) r.source);
    CHECK(r.free_bytes == 35 * GiB,                   "capacity free %zu, want %zu", r.free_bytes, (size_t) (35 * GiB));
    CHECK(r.resident_bytes == 0,                      "capacity resident %zu", r.resident_bytes);
    CHECK(r.clamped == 0,                             "capacity clamp %d", r.clamped);
    CHECK(std::strcmp(fmt(&r), "free 35840 MiB of 36864 MiB, capacity fallback") == 0, "capacity text '%s'", fmt(&r));

    // a resident figure that did not read changes nothing: the fallback is the same figure
    const struct ggml_cl_mem_report unread = make(36 * GiB, 24 * GiB, 0);
    CHECK(unread.free_bytes == 35 * GiB,              "unread free %zu", unread.free_bytes);
    CHECK(unread.resident_bytes == 0,                 "unread resident %zu", unread.resident_bytes);
    CHECK(unread.source == GGML_CL_MEM_SOURCE_CAPACITY, "unread source %d", (int) unread.source);

    // a card smaller than the margin: free 0, never a wrapped size_t
    const struct ggml_cl_mem_report small = make(512 * MiB, 0, 0);
    CHECK(small.free_bytes == 0,                      "small free %zu", small.free_bytes);
    const struct ggml_cl_mem_report empty = make(0, 0, 0);
    CHECK(empty.free_bytes == 0,                      "empty free %zu", empty.free_bytes);
    const struct ggml_cl_mem_report exact = make(GiB, 0, 0);
    CHECK(exact.free_bytes == 0,                      "exact-margin free %zu", exact.free_bytes);
}

// ---------------------------------------------------------------------------------------------
// the clamp: a resident figure at or above the total gives 0, never a negative free

static void test_clamp(void) {
    const struct ggml_cl_mem_report at = make(24 * GiB, 24 * GiB, 1);
    CHECK(at.free_bytes == 0,   "clamp at free %zu", at.free_bytes);
    CHECK(at.clamped == 1,      "clamp at %d", at.clamped);
    CHECK(std::strcmp(fmt(&at), "free 0 MiB of 24576 MiB, measured (clamped at the capacity)") == 0,
          "clamp at text '%s'", fmt(&at));

    const struct ggml_cl_mem_report over = make(24 * GiB, 30 * GiB, 1);
    CHECK(over.free_bytes == 0, "clamp over free %zu", over.free_bytes);
    CHECK(over.clamped == 1,    "clamp over %d", over.clamped);
    CHECK(over.resident_bytes == 30 * GiB, "clamp over resident %zu", over.resident_bytes);

    // every resident figure above the total clamps; none of them wraps
    const size_t total = 24 * GiB;
    for (size_t step = 1; step <= 8; ++step) {
        const struct ggml_cl_mem_report r = make(total, total + step * GiB, 1);
        CHECK(r.free_bytes == 0 && r.clamped == 1, "clamp %zu: free %zu clamped %d", step, r.free_bytes, r.clamped);
    }
    // an empty card never reports a clamp
    const struct ggml_cl_mem_report none = make(0, 0, 1);
    CHECK(none.clamped == 0 && none.free_bytes == 0, "clamp none: free %zu clamped %d", none.free_bytes, none.clamped);
}

// ---------------------------------------------------------------------------------------------
// the exact MiB rendering: whole MiB, truncated, plus the source's word

static void test_mib(void) {
    const struct ggml_cl_mem_report a = make(2048 * MiB, 1024 * MiB, 1);
    CHECK(std::strcmp(fmt(&a), "free 1024 MiB of 2048 MiB, measured") == 0, "mib measured '%s'", fmt(&a));

    const struct ggml_cl_mem_report b = make(2048 * MiB, 0, 0);
    CHECK(std::strcmp(fmt(&b), "free 1024 MiB of 2048 MiB, capacity fallback") == 0, "mib capacity '%s'", fmt(&b));

    // below one MiB the rendering is 0 MiB and not a rounded 1
    const struct ggml_cl_mem_report c = make(3 * MiB + 12345, 0, 1);
    CHECK(std::strcmp(fmt(&c), "free 3 MiB of 3 MiB, measured") == 0, "mib trunc '%s'", fmt(&c));

    const struct ggml_cl_mem_report small = make(MiB - 1, 0, 1);
    CHECK(std::strcmp(fmt(&small), "free 0 MiB of 0 MiB, measured") == 0, "mib sub '%s'", fmt(&small));

    // the clamp's mark only where the figure was clamped
    CHECK(std::strstr(fmt(&a), "clamped") == nullptr, "mib no-clamp mark '%s'", fmt(&a));

    // a too small buffer is truncated by snprintf and never overruns
    char tiny[8];
    ggml_cl_mem_report_format(tiny, sizeof(tiny), &a);
    CHECK(std::strlen(tiny) == 7, "mib tiny '%s' len %zu", tiny, std::strlen(tiny));
}

#ifdef GGML_TEST_MEM_REPORT_RED
// ---------------------------------------------------------------------------------------------
// today's rule, asserted: the capacity less the 1 GiB margin, whatever is resident. This group is the
// RED proof - it fails on this header by construction and passes only while make() ignores the reading.

static void test_today_rule_red(void) {
    const struct ggml_cl_mem_report r = make(36 * GiB, 24 * GiB, 1);
    CHECK(r.free_bytes == 35 * GiB, "today free %zu, want %zu", r.free_bytes, (size_t) (35 * GiB));
    CHECK(r.source == GGML_CL_MEM_SOURCE_CAPACITY, "today source %d", (int) r.source);
}
#endif

#if !defined(_WIN32)
// ---------------------------------------------------------------------------------------------
// the reader: the card query's answer, a counter file, a device directory, the card by PCI address

static bool write_file(const char * path, const char * text) {
    std::FILE * f = std::fopen(path, "w");
    if (f == nullptr) {
        return false;
    }
    std::fputs(text, f);
    std::fclose(f);
    return true;
}

static bool make_dir(const std::string & path) {
    return mkdir(path.c_str(), 0700) == 0;
}

// a fixture card tree: <root>/bus/pci/devices/<bdf>/drm/<card>/device/<counter>
static std::string fixture_tree(const std::string & root, const char * bdf, const char * card, const char * counter,
                                const char * text) {
    const std::string dev = root + "/bus/pci/devices/" + bdf;
    make_dir(root);
    make_dir(root + "/bus");
    make_dir(root + "/bus/pci");
    make_dir(root + "/bus/pci/devices");
    make_dir(dev);
    make_dir(dev + "/drm");
    make_dir(dev + "/drm/" + card);
    make_dir(dev + "/drm/" + card + "/device");
    const std::string path = dev + "/drm/" + card + "/device/" + counter;
    write_file(path.c_str(), text);
    return path;
}

static void test_reader(void) {
    char tmpl[] = "/tmp/ggml-cl-mem-report-XXXXXX";
    const char * made = mkdtemp(tmpl);
    if (made == nullptr) {
        std::printf("FAIL: opencl mem report no temporary directory\n");
        ++g_checks;
        ++g_failed;
        return;
    }
    const std::string tmp = made;

    // (0) the card query's answer comes first and wins over every file; its absence is no figure, and its
    // reason is carried into the log
    {
        const std::string file = tmp + "/counter_loses";
        write_file(file.c_str(), "1073741824\n");
        struct ggml_cl_mem_paths p = paths_of(nullptr, file.c_str(), nullptr, nullptr);
        p.card_measured = 1;
        p.card_bytes    = 8 * GiB;
        p.card_why      = "the card's region query";
        const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(&p);
        CHECK(rd.measured == 1 && rd.bytes == 8 * GiB, "reader card measured %d bytes %zu", rd.measured, rd.bytes);
        CHECK(std::strcmp(rd.why, "the card's region query") == 0, "reader card why '%s'", rd.why);
        const struct ggml_cl_mem_report r = ggml_cl_mem_report_read(36 * GiB, &p, nullptr);
        CHECK(r.source == GGML_CL_MEM_SOURCE_MEASURED && r.free_bytes == 28 * GiB,
              "reader card report source %d free %zu", (int) r.source, r.free_bytes);

        // no answer: the files decide, and the query's reason stays the log's first word
        p.card_measured = 0;
        p.card_bytes    = 0;
        p.card_why      = "no xe render fd";
        const struct ggml_cl_mem_reading f = ggml_cl_mem_read_resident(&p);
        CHECK(f.measured == 1 && f.bytes == GiB, "reader card-absent measured %d bytes %zu", f.measured, f.bytes);

        p.file = nullptr;
        const struct ggml_cl_mem_reading none = ggml_cl_mem_read_resident(&p);
        CHECK(none.measured == 0 && std::strcmp(none.why, "no xe render fd") == 0,
              "reader card-fallback measured %d why '%s'", none.measured, none.why);
    }

    // (1) one counter file: plain bytes read, a suffix and an empty file refused
    {
        const std::string ok = tmp + "/counter_ok";
        write_file(ok.c_str(), "25769803776\n");
        struct ggml_cl_mem_paths p = paths_of(nullptr, ok.c_str(), nullptr, nullptr);
        const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(&p);
        CHECK(rd.measured == 1, "reader file measured %d", rd.measured);
        CHECK(rd.bytes == 24 * GiB, "reader file bytes %zu", rd.bytes);

        const std::string suffix = tmp + "/counter_suffix";
        write_file(suffix.c_str(), "12 GiB\n");        // the fdinfo grammar is not a sysfs figure
        p.file = suffix.c_str();
        const struct ggml_cl_mem_reading bad = ggml_cl_mem_read_resident(&p);
        CHECK(bad.measured == 0 && bad.bytes == 0, "reader suffix measured %d bytes %zu", bad.measured, bad.bytes);

        const std::string empty = tmp + "/counter_empty";
        write_file(empty.c_str(), "");
        p.file = empty.c_str();
        const struct ggml_cl_mem_reading e = ggml_cl_mem_read_resident(&p);
        CHECK(e.measured == 0 && e.bytes == 0, "reader empty measured %d bytes %zu", e.measured, e.bytes);

        p.file = (tmp + "/counter_missing").c_str();
        const struct ggml_cl_mem_reading m = ggml_cl_mem_read_resident(&p);
        CHECK(m.measured == 0 && m.bytes == 0, "reader missing measured %d bytes %zu", m.measured, m.bytes);
    }

    // (2) a device directory: the counter beside the driver's other files
    {
        const std::string dir = tmp + "/card_device";
        make_dir(dir);
        write_file((dir + "/mem_info_vram_used").c_str(), "1073741824\n");
        struct ggml_cl_mem_paths p = paths_of(nullptr, nullptr, dir.c_str(), nullptr);
        const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(&p);
        CHECK(rd.measured == 1 && rd.bytes == GiB, "reader dir measured %d bytes %zu", rd.measured, rd.bytes);

        // the device's directory with the driver's files but no counter (the xe class): nothing reads
        const std::string bare = tmp + "/card_device_bare";
        make_dir(bare);
        write_file((bare + "/uevent").c_str(), "DRIVER=xe\n");
        p.dev_dir = bare.c_str();
        const struct ggml_cl_mem_reading none = ggml_cl_mem_read_resident(&p);
        CHECK(none.measured == 0 && none.bytes == 0, "reader bare measured %d bytes %zu", none.measured, none.bytes);
        CHECK(none.why != nullptr, "reader bare why is null");
    }

    // (3) the card found by the PCI address: <root>/bus/pci/devices/<bdf>/drm/card*/device
    {
        const std::string root = tmp + "/sys";
        fixture_tree(root, "0000:06:00.0", "card1", "mem_info_vram_used", "3221225472\n");
        struct ggml_cl_mem_paths p = paths_of(root.c_str(), nullptr, nullptr, "0000:06:00.0");
        const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(&p);
        CHECK(rd.measured == 1 && rd.bytes == 3 * GiB, "reader bdf measured %d bytes %zu", rd.measured, rd.bytes);

        // a render node alone is not a card
        const std::string root2 = tmp + "/sys2";
        fixture_tree(root2, "0000:07:00.0", "renderD128", "mem_info_vram_used", "3221225472\n");
        p.sys_root = root2.c_str();
        p.bdf = "0000:07:00.0";
        const struct ggml_cl_mem_reading rn = ggml_cl_mem_read_resident(&p);
        CHECK(rn.measured == 0 && rn.bytes == 0, "reader render measured %d bytes %zu", rn.measured, rn.bytes);

        // a card whose device directory has no counter
        const std::string root3 = tmp + "/sys3";
        fixture_tree(root3, "0000:08:00.0", "card0", "uevent", "DRIVER=xe\n");
        p.sys_root = root3.c_str();
        p.bdf = "0000:08:00.0";
        const struct ggml_cl_mem_reading nc = ggml_cl_mem_read_resident(&p);
        CHECK(nc.measured == 0 && nc.bytes == 0, "reader no-counter measured %d bytes %zu", nc.measured, nc.bytes);

        // a PCI address with no card at all
        p.bdf = "0000:99:00.0";
        const struct ggml_cl_mem_reading no = ggml_cl_mem_read_resident(&p);
        CHECK(no.measured == 0 && no.bytes == 0, "reader no-card measured %d bytes %zu", no.measured, no.bytes);

        // the whole report through the reader: a reading card and its absence
        p.sys_root = root.c_str();
        p.bdf = "0000:06:00.0";
        const struct ggml_cl_mem_report hit = ggml_cl_mem_report_read(36 * GiB, &p, nullptr);
        CHECK(hit.source == GGML_CL_MEM_SOURCE_MEASURED, "reader report source %d", (int) hit.source);
        CHECK(hit.free_bytes == 33 * GiB, "reader report free %zu, want %zu", hit.free_bytes, (size_t) (33 * GiB));

        p.bdf = "0000:99:00.0";
        const struct ggml_cl_mem_report miss = ggml_cl_mem_report_read(36 * GiB, &p, nullptr);
        CHECK(miss.source == GGML_CL_MEM_SOURCE_CAPACITY, "reader report miss source %d", (int) miss.source);
        CHECK(miss.free_bytes == 35 * GiB, "reader report miss free %zu", miss.free_bytes);
    }

    // (4) no path at all: the report is the fallback the backend reported before this header
    {
        struct ggml_cl_mem_paths p = paths_of(tmp.c_str(), nullptr, nullptr, nullptr);
        struct ggml_cl_mem_reading rd;
        const struct ggml_cl_mem_report r = ggml_cl_mem_report_read(36 * GiB, &p, &rd);
        CHECK(rd.measured == 0, "reader none measured %d", rd.measured);
        CHECK(r.source == GGML_CL_MEM_SOURCE_CAPACITY && r.free_bytes == 35 * GiB,
              "reader none source %d free %zu", (int) r.source, r.free_bytes);
    }

    // (5) the environment overrides: the counter file wins, an unset knob is the default
    {
        const std::string env = tmp + "/counter_env";
        write_file(env.c_str(), "536870912\n");
        setenv("GGML_OPENCL_MEM_COUNTER_FILE", env.c_str(), 1);
        struct ggml_cl_mem_paths p = ggml_cl_mem_paths_default("0000:06:00.0");
        const struct ggml_cl_mem_reading rd = ggml_cl_mem_read_resident(&p);
        CHECK(rd.measured == 1 && rd.bytes == 512 * MiB, "reader env measured %d bytes %zu", rd.measured, rd.bytes);
        CHECK(p.sys_root != nullptr && std::strcmp(p.sys_root, "/sys") == 0, "reader env sys root '%s'",
              p.sys_root ? p.sys_root : "(null)");
        unsetenv("GGML_OPENCL_MEM_COUNTER_FILE");
        p = ggml_cl_mem_paths_default("");
        CHECK(p.file == nullptr && p.bdf == nullptr, "reader env unset file '%s' bdf '%s'",
              p.file ? p.file : "(null)", p.bdf ? p.bdf : "(null)");
    }
}
// ---------------------------------------------------------------------------------------------
// the card query: this process's xe clients from a fixture fdinfo directory

static void test_card(void) {
    char tmpl[] = "/tmp/ggml-cl-card-XXXXXX";
    const char * made = mkdtemp(tmpl);
    if (made == nullptr) {
        std::printf("FAIL: opencl mem report no card temporary directory\n");
        ++g_checks;
        ++g_failed;
        return;
    }
    const std::string dir = made;

    // two render fds of one client repeat the same residency: one entry, one figure
    const char * entry = "pos:\t0\nflags:\t02100002\n"
                         "drm-driver:\txe\ndrm-client-id:\t7\ndrm-pdev:\t0000:03:00.0\n"
                         "drm-resident-vram0:\t1048576 KiB\ndrm-resident-gtt:\t2048 KiB\n";
    write_file((dir + "/3").c_str(), entry);
    write_file((dir + "/4").c_str(), entry);
    // another driver's entry is not this figure
    write_file((dir + "/5").c_str(), "drm-driver:\ti915\ndrm-client-id:\t8\ndrm-pdev:\t0000:03:00.0\n"
                                      "drm-resident-vram0:\t512 KiB\n");
    // no fd name: not an fdinfo entry
    write_file((dir + "/notes").c_str(), entry);

    ggml_card::FdinfoScan scan;
    ggml_card::scan_fdinfo(dir.c_str(), scan);
    CHECK(scan.clients.size() == 1, "card clients %zu, want 1", scan.clients.size());
    CHECK(scan.entries == 2, "card entries %zu, want 2", scan.entries);
    CHECK(scan.deduped == 1, "card deduped %zu, want 1", scan.deduped);
    CHECK(scan.clients.front().client_id == 7, "card client id %lld", scan.clients.front().client_id);
    CHECK(scan.clients.front().vram0 == GiB,  "card vram0 %zu", scan.clients.front().vram0);
    CHECK(scan.clients.front().gtt == 2 * MiB, "card gtt %zu", scan.clients.front().gtt);
    // which of the two fds the directory lists first is the file system's choice; one entry keeps one
    const int kept_fd = scan.clients.front().fd;
    CHECK(kept_fd == 3 || kept_fd == 4, "card fd %d, want one of the two render fds", kept_fd);

    // the pdev the device reports selects the client; another pdev is no figure
    const ggml_card::FdinfoAgg agg = ggml_card::sum_fdinfo(scan, "0000:03:00.0");
    CHECK(agg.measured && agg.vram0 == GiB && agg.fd == kept_fd, "card agg measured %d vram0 %zu fd %d (kept %d)",
          (int) agg.measured, agg.vram0, agg.fd, kept_fd);
    const ggml_card::FdinfoAgg other = ggml_card::sum_fdinfo(scan, "0000:04:00.0");
    CHECK(!other.measured && other.why != nullptr, "card other measured %d why '%s'",
          (int) other.measured, other.why != nullptr ? other.why : "(null)");

    // no xe render fd: the query has no handle and says so
    const ggml_card::CardQuery nofd = ggml_card::xe_query_card(-1);
    CHECK(!nofd.ok && !nofd.why.empty(), "card nofd ok %d why '%s'", (int) nofd.ok, nofd.why.c_str());

    // an empty directory holds no xe client
    const std::string empty = dir + "/empty";
    make_dir(empty);
    ggml_card::FdinfoScan none;
    ggml_card::scan_fdinfo(empty.c_str(), none);
    CHECK(none.clients.empty() && none.entries == 0, "card empty clients %zu entries %zu",
          none.clients.size(), none.entries);
}
#endif // !_WIN32

// ---------------------------------------------------------------------------------------------
// the backend's wiring: it includes the header and hands the report out

static char * read_text(const char * path) {
    std::FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        return nullptr;
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        std::fclose(f);
        return nullptr;
    }
    char * buf = (char *) std::malloc((size_t) n + 1);
    const size_t got = std::fread(buf, 1, (size_t) n, f);
    buf[got] = '\0';
    std::fclose(f);
    return buf;
}

#ifndef GGML_OPENCL_SRC_PATH
#define GGML_OPENCL_SRC_PATH "ggml/src/ggml-opencl/ggml-opencl.cpp"
#endif

static void test_wiring(void) {
    char * src = read_text(GGML_OPENCL_SRC_PATH);
    if (src == nullptr) {
        std::printf("FAIL: opencl mem report cannot read %s\n", GGML_OPENCL_SRC_PATH);
        ++g_checks;
        ++g_failed;
        return;
    }

    CHECK(std::strstr(src, "#include \"ggml-opencl-mem-report.h\"") != nullptr,
          "wiring: the backend does not include the header");
    CHECK(std::strstr(src, "ggml_cl_mem_report_read(") != nullptr,
          "wiring: the backend does not hand the report out");
    CHECK(std::strstr(src, "#include \"ggml-opencl-card-query.h\"") != nullptr,
          "wiring: the backend does not include the card query's header");
    CHECK(std::strstr(src, "ggml_card::card_used(") != nullptr,
          "wiring: the backend does not ask the card query");
    // the constant subtraction of the report is gone: the margin lives in the header alone
    CHECK(std::strstr(src, "opencl_extra_margin") == nullptr,
          "wiring: the backend still subtracts a margin of its own");
    std::free(src);
}

int main(void) {
    test_measured();
    test_capacity();
    test_clamp();
    test_mib();
#ifdef GGML_TEST_MEM_REPORT_RED
    test_today_rule_red();
#endif
#if !defined(_WIN32)
    test_reader();
    test_card();
#endif
    test_wiring();

    std::printf("opencl mem report: %d checks, %d failed\n", g_checks, g_failed);

    return g_failed ? 1 : 0;
}