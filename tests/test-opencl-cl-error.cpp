// Device-free tests for the CL error line (ggml-opencl-cl-error.h) and for the launch path that
// fills it.
//
// A 27B model on one card aborted at load with "clWaitForEvents(1,&evt) error -14" and nothing
// else: not which op was running, not how many bytes the launch that died moved. The allocation
// path already names its size; a launch or a wait goes through CL_CHECK, which printed only the
// expression, the number and file:line. CL_CHECK now appends what the backend was working on.
//
// T-A: a filled breadcrumb renders the op and every byte count.
// T-B: an empty one says so ("(no op recorded)", "n/a") rather than printing a zero it never saw.
// T-C: a -5 (CL_OUT_OF_RESOURCES) and a -14 line both keep the failed call and file:line.
// T-D: the numbers are exact and stay in MiB: a 1536 MiB destination prints 1536.00 MiB.
// T-S: reads ggml-opencl.cpp itself: CL_CHECK's failure branch prints the breadcrumb, the launch
// path records it at one site, and the byte counter is fed where buffers come and go.
//
// No GPU, no OpenCL runtime, no shell.
#include "ggml-opencl-cl-error.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static int g_ok = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

static std::string t_slurp(const char * path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// the line CL_CHECK's failure branch prints, minus its "ggml_opencl: " prefix and newline
static std::string t_line(const char * expr, int err, const char * file, int line,
                          const struct ggml_cl_breadcrumb * bc) {
    char buf[512];
    ggml_cl_format_error(buf, sizeof(buf), expr, err, file, line, bc);
    return std::string(buf);
}

static int t_has(const std::string & s, const char * what) {
    return s.find(what) != std::string::npos;
}

static struct ggml_cl_breadcrumb t_full_bc(void) {
    struct ggml_cl_breadcrumb b = GGML_CL_BREADCRUMB_INIT;
    b.op           = "MUL_MAT";
    b.dst          = 1536ull * 1024ull * 1024ull;
    b.src0         = 1024ull * 1024ull * 1024ull;
    b.src1         = 512ull * 1024ull;
    b.device_total = 7680ull * 1024ull * 1024ull;
    b.resident     = 6912ull * 1024ull * 1024ull;
    return b;
}

//------------------------------------------------------------------------------
// T-A: a filled breadcrumb names the op and the bytes
//------------------------------------------------------------------------------

static void t_filled(void) {
    const struct ggml_cl_breadcrumb b = t_full_bc();
    const std::string line = t_line("clEnqueueNDRangeKernel(queue, kernel, 3, NULL, gws, lws, 0, NULL, NULL)",
                                    -5, "ggml-opencl.cpp", 113, &b);

    CHECK(t_has(line, "op=MUL_MAT"), "the line does not name the op: %s", line.c_str());
    CHECK(t_has(line, "dst=1536.00 MiB"), "the line does not name the destination's bytes: %s", line.c_str());
    CHECK(t_has(line, "src0=1024.00 MiB"), "the line does not name src0's bytes: %s", line.c_str());
    CHECK(t_has(line, "src1=0.50 MiB"), "the line does not name src1's bytes: %s", line.c_str());
    CHECK(t_has(line, "resident=6912.00 MiB"), "the line does not name the resident bytes: %s", line.c_str());
    CHECK(t_has(line, "device=7680.00 MiB"), "the line does not name the device's bytes: %s", line.c_str());
    CHECK(t_has(line, "clEnqueueNDRangeKernel(queue, kernel, 3"), "the line does not name the failed call: %s",
          line.c_str());
    CHECK(t_has(line, "error -5"), "the line does not name the error: %s", line.c_str());
    CHECK(!t_has(line, GGML_CL_BREADCRUMB_NO_OP), "a filled breadcrumb says it is empty: %s", line.c_str());
    CHECK(line.find('\n') == std::string::npos, "the line is not one line: %s", line.c_str());

    // only what the dispatch knows is printed; a source the node does not have stays "n/a"
    struct ggml_cl_breadcrumb one = t_full_bc();
    one.src1 = GGML_CL_BREADCRUMB_UNKNOWN;
    const std::string l1 = t_line("clFinish(queue)", -14, "ggml-opencl.cpp", 9000, &one);
    CHECK(t_has(l1, "src1=n/a"), "an unknown src1 is not n/a: %s", l1.c_str());
    CHECK(t_has(l1, "src0=1024.00 MiB"), "a known src0 was lost: %s", l1.c_str());
}

//------------------------------------------------------------------------------
// T-B: an empty breadcrumb says so instead of guessing
//------------------------------------------------------------------------------

static void t_empty(void) {
    const struct ggml_cl_breadcrumb none = GGML_CL_BREADCRUMB_INIT;
    const std::string line = t_line("clWaitForEvents(1,&evt)", -14, "ggml-opencl.cpp", 113, &none);

    CHECK(t_has(line, GGML_CL_BREADCRUMB_NO_OP), "an empty breadcrumb does not say so: %s", line.c_str());
    CHECK(t_has(line, "dst=n/a") && t_has(line, "src0=n/a") && t_has(line, "src1=n/a") &&
          t_has(line, "resident=n/a") && t_has(line, "device=n/a"),
          "an empty breadcrumb prints a byte count it never saw: %s", line.c_str());
    CHECK(line.find("MiB") == std::string::npos, "an empty breadcrumb prints a unit: %s", line.c_str());
    CHECK(t_has(line, "clWaitForEvents(1,&evt)") && t_has(line, "error -14"),
          "the empty breadcrumb lost the call or the error: %s", line.c_str());

    // a breadcrumb pointer CL_CHECK has never had (a failure before the first dispatch) reads
    // the same as an empty one
    const std::string nul = t_line("clWaitForEvents(1,&evt)", -14, "ggml-opencl.cpp", 113, NULL);
    CHECK(nul == line, "a NULL breadcrumb and an empty one differ:\n  %s\n  %s", line.c_str(), nul.c_str());

    // an op name the dispatch cleared (an empty string) is not an op
    struct ggml_cl_breadcrumb cleared = t_full_bc();
    cleared.op = "";
    const std::string cl = t_line("clFlush(queue)", -5, "ggml-opencl.cpp", 7, &cleared);
    CHECK(t_has(cl, GGML_CL_BREADCRUMB_NO_OP), "a cleared op name is not the placeholder: %s", cl.c_str());

    // a buffer too small still returns a terminated line, never an overrun
    char tiny[24];
    tiny[0] = '\0';
    const size_t need = ggml_cl_format_error(tiny, sizeof(tiny), "clWaitForEvents(1,&evt)", -14,
                                             "ggml-opencl.cpp", 113, &none);
    CHECK(need >= sizeof(tiny), "a short line reported %zu chars, expected more than %zu", need, sizeof(tiny));
    CHECK(strlen(tiny) < sizeof(tiny), "the small buffer is not terminated: %s", tiny);
    CHECK(line.compare(0, strlen(tiny), std::string(tiny)) == 0,
          "the truncated line is not the whole line's head: %s vs %s", tiny, line.c_str());
}

//------------------------------------------------------------------------------
// T-C: both error codes keep the failed call and file:line
//------------------------------------------------------------------------------

static void t_err_lines(void) {
    const struct ggml_cl_breadcrumb b = t_full_bc();
    // -5 is CL_OUT_OF_RESOURCES, -14 CL_INVALID_BUFFER_SIZE (the numbers a load abort shows); the
    // test names them as numbers so it builds without an OpenCL SDK
    const std::string e5  = t_line("clEnqueueNDRangeKernel(k, 1, gws, NULL, 0, NULL, NULL)", -5,
                                   "ggml-opencl.cpp", 113, &b);
    const std::string e14 = t_line("clWaitForEvents(1,&evt)", -14, "ggml-opencl.cpp", 113, &b);

    CHECK(t_has(e5, "at ggml-opencl.cpp:113"), "the -5 line lost file:line: %s", e5.c_str());
    CHECK(t_has(e14, "at ggml-opencl.cpp:113"), "the -14 line lost file:line: %s", e14.c_str());
    CHECK(t_has(e5, "error -5") && t_has(e14, "error -14"), "an error number is missing: %s | %s",
          e5.c_str(), e14.c_str());
    CHECK(t_has(e5, "op=MUL_MAT") && t_has(e14, "op=MUL_MAT"), "an error line lost the op: %s | %s",
          e5.c_str(), e14.c_str());

    // the file and the line come from the call site, not from the header
    const std::string other = t_line("clWaitForEvents(1,&evt)", -14, "other.cpp", 20501, &b);
    CHECK(t_has(other, "at other.cpp:20501"), "another call site does not name itself: %s", other.c_str());
}

//------------------------------------------------------------------------------
// T-D: the byte counts are exact and stay in MiB
//------------------------------------------------------------------------------

static void t_numbers(void) {
    struct ggml_cl_breadcrumb b = GGML_CL_BREADCRUMB_INIT;

    b.dst = 1536ull * 1024ull * 1024ull;   // 1.5 GiB: the number a 27B weight buffer carries
    std::string line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=1536.00 MiB"), "1536 MiB is not 1536.00 MiB: %s", line.c_str());
    CHECK(line.find("GiB") == std::string::npos, "the line switched to GiB: %s", line.c_str());
    CHECK(!t_has(line, "1.50"), "1536 MiB was shrunk to 1.50: %s", line.c_str());

    b.dst = 1024ull * 1024ull * 1024ull;   // one whole GiB stays 1024 MiB
    line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=1024.00 MiB"), "1 GiB is not 1024.00 MiB: %s", line.c_str());

    b.dst = 1024ull * 1024ull + 512ull * 1024ull;   // a half: 1.50 MiB, two decimals, no rounding away
    line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=1.50 MiB"), "1536 KiB is not 1.50 MiB: %s", line.c_str());

    b.dst = 1ull << 40;                    // 1 TiB, beyond any card: no overflow, still MiB
    line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=1048576.00 MiB"), "1 TiB is not 1048576.00 MiB: %s", line.c_str());

    b.dst = 0;                             // a real zero prints 0.00 MiB; an unknown one prints n/a
    line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=0.00 MiB"), "a zero destination is not 0.00 MiB: %s", line.c_str());

    b.dst = 1ull;                          // the resolution the allocation error line already has
    line = t_line("clFinish(queue)", -5, "f.cpp", 1, &b);
    CHECK(t_has(line, "dst=0.00 MiB"), "one byte is not 0.00 MiB: %s", line.c_str());
}

//------------------------------------------------------------------------------
// T-S: the backend's own text
//------------------------------------------------------------------------------

// the CL_CHECK macro body, as the source has it
static std::string t_cl_check(const std::string & src) {
    const size_t begin = src.find("#define CL_CHECK(err)");
    if (begin == std::string::npos) {
        return "";
    }
    const size_t end = src.find("} while (0)", begin);
    if (end == std::string::npos) {
        return "";
    }
    return src.substr(begin, end - begin);
}

static size_t t_count(const std::string & s, const std::string & what) {
    size_t n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) {
        ++n;
    }
    return n;
}

static void t_source(void) {
    const std::string src = t_slurp(GGML_OPENCL_SRC_PATH);
    CHECK(!src.empty(), "%s: not readable", GGML_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    CHECK(t_has(src, "ggml-opencl-cl-error.h"), "the backend does not include ggml-opencl-cl-error.h");

    const std::string chk = t_cl_check(src);
    CHECK(!chk.empty(), "CL_CHECK's body was not found in the source");
    if (chk.empty()) {
        return;
    }
    // what the failure branch prints today, so a red here shows the line the log had
    CHECK(t_has(chk, "ggml_cl_format_error"),
          "CL_CHECK's failure branch prints no breadcrumb. today's macro:\n%s", chk.c_str());
    CHECK(t_has(chk, "g_cl_bc"), "CL_CHECK does not read the recorded breadcrumb:\n%s", chk.c_str());
    CHECK(t_has(chk, "#err") && t_has(chk, "__FILE__") && t_has(chk, "__LINE__"),
          "CL_CHECK lost the failed call or file:line:\n%s", chk.c_str());
    CHECK(t_has(chk, "GGML_ASSERT"), "CL_CHECK no longer asserts:\n%s", chk.c_str());

    // the record must exist before the macro reads it
    const size_t decl = src.find("ggml_cl_breadcrumb * g_cl_bc");
    const size_t macr = src.find("#define CL_CHECK(err)");
    CHECK(decl != std::string::npos && decl < macr,
          "the breadcrumb global is not declared before CL_CHECK (decl %zu, macro %zu)", decl, macr);

    CHECK(t_has(src, "ggml_cl_breadcrumb cl_bc"), "the backend context carries no breadcrumb");

    // one setter, called where the backend hands work to the device: the context's own launch and
    // the two buffer transfers. Declaration, definition, three records - not a hundred call sites.
    CHECK(t_count(src, "ggml_cl_breadcrumb(") == 5,
          "ggml_cl_breadcrumb( appears %zu times, expected 5 (one declaration, one definition, "
          "one record per dispatch site)", t_count(src, "ggml_cl_breadcrumb("));

    const size_t enq = src.find("void enqueue_ndrange_kernel(cl_kernel kernel");
    const size_t nxt = src.find("const void * get_adreno_bin_kernel", enq);
    CHECK(enq != std::string::npos && nxt != std::string::npos && nxt > enq,
          "the launch path was not found in the source (enqueue at %zu, next member at %zu)", enq, nxt);
    if (enq != std::string::npos && nxt != std::string::npos && nxt > enq) {
        const std::string body = src.substr(enq, nxt - enq);
        CHECK(t_count(body, "ggml_cl_breadcrumb(") == 1,
              "the launch path records the breadcrumb at %zu sites, expected 1",
              t_count(body, "ggml_cl_breadcrumb("));
        CHECK(t_has(body, "ggml_cl_breadcrumb(this, tensor)"),
              "the launch path does not record the op it is launching:\n%s", body.c_str());
    }

    // a load dies on a weight upload, before any graph op ran, so the transfers record too
    CHECK(t_count(src, "static void ggml_backend_opencl_buffer_set_tensor(") == 1 &&
          t_count(src, "static void ggml_backend_opencl_buffer_get_tensor(") == 1,
          "the buffer transfer functions were not found");
    const size_t st = src.find("static void ggml_backend_opencl_buffer_set_tensor(");
    const size_t gt = src.find("static void ggml_backend_opencl_buffer_get_tensor(");
    if (st != std::string::npos) {
        const size_t st_end = (gt != std::string::npos && gt > st) ? gt : src.size();
        const std::string body = src.substr(st, st_end - st);
        CHECK(t_count(body, "ggml_cl_breadcrumb(") == 1 && t_has(body, ", tensor);"),
              "the weight upload does not record the tensor it is writing (%zu records)",
              t_count(body, "ggml_cl_breadcrumb("));
    }
    if (gt != std::string::npos) {
        const std::string body = src.substr(gt);
        CHECK(t_count(body, "ggml_cl_breadcrumb(") >= 1,
              "the read-back does not record the tensor it is reading");
    }

    // the byte counter is fed where buffers come and go
    CHECK(t_has(src, "mem_resident += size"), "alloc_buffer does not count the bytes it hands out");
    CHECK(t_has(src, "mem_resident -= ctx->bytes"), "free_buffer does not count the bytes it returns");
}

int main() {
    t_filled();
    t_empty();
    t_err_lines();
    t_numbers();
    t_source();
    std::printf("test-opencl-cl-error: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad ? 1 : 0;
}
