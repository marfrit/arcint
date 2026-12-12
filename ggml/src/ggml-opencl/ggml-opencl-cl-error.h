// ggml-opencl-cl-error.h - the line a failed OpenCL call prints, as one pure function (no cl_
// call, no backend state), so a CPU test can feed it a breadcrumb and read the text back.
//
// A load abort said "clWaitForEvents(1,&evt) error -14 at ggml-opencl.cpp:113" and nothing else:
// not which op was in flight, not how many bytes it moved, so a reader had nothing to bisect. The
// allocation path already names its size; a launch or a wait did not. This renders the failed
// call, its error number, file:line, and what the backend last recorded dispatching: the op, the
// destination's and the inputs' byte counts, and the bytes the backend holds against the card's.
// An op the dispatch never set prints "(no op recorded)" and its sizes print "n/a" - a number the
// backend never saw is not a zero.
//
// Byte counts print in MiB with two decimals, the unit and the resolution ggml_backend_opencl_-
// buffer_type_alloc_buffer already uses; they never roll up to GiB, so a 1536 MiB buffer reads
// 1536.00 MiB. A count under 0.005 MiB prints 0.00 MiB.
#ifndef GGML_OPENCL_CL_ERROR_H
#define GGML_OPENCL_CL_ERROR_H

#include <stddef.h>
#include <stdio.h>

// a byte count the dispatch does not have (a node without that input, a device never read)
#define GGML_CL_BREADCRUMB_UNKNOWN ((size_t) -1)
// what the line says when no op was recorded
#define GGML_CL_BREADCRUMB_NO_OP "(no op recorded)"

struct ggml_cl_breadcrumb {
    const char * op;           // the dispatched op's name, a static string; NULL: nothing yet
    size_t dst;                // the destination tensor's bytes
    size_t src0;               // src[0]'s bytes, GGML_CL_BREADCRUMB_UNKNOWN when the node has none
    size_t src1;               // src[1]'s bytes, GGML_CL_BREADCRUMB_UNKNOWN when the node has none
    size_t device_total;       // the device's total global memory
    size_t resident;           // bytes this backend allocated through its buffer type and still holds
};

#define GGML_CL_BREADCRUMB_INIT \
    { NULL, GGML_CL_BREADCRUMB_UNKNOWN, GGML_CL_BREADCRUMB_UNKNOWN, GGML_CL_BREADCRUMB_UNKNOWN, \
      GGML_CL_BREADCRUMB_UNKNOWN, GGML_CL_BREADCRUMB_UNKNOWN }

// one byte count: "1536.00 MiB", or "n/a" for a count the dispatch does not have
static inline size_t ggml_cl_format_bytes(char * out, size_t out_sz, size_t bytes) {
    if (bytes == GGML_CL_BREADCRUMB_UNKNOWN) {
        return snprintf(out, out_sz, "n/a");
    }
    return snprintf(out, out_sz, "%.2f MiB", (double) bytes / (1024.0 * 1024.0));
}

// The whole line, without a trailing newline:
//   <expr> error <err> at <file>:<line> | op=<op> dst=<b> src0=<b> src1=<b> resident=<b> device=<b>
// bc == NULL reads as a breadcrumb nothing was recorded into. Returns the length the line would
// need, so a value >= out_sz means out holds a truncated (but terminated) line.
static inline size_t ggml_cl_format_error(char * out, size_t out_sz,
                                          const char * expr, int err,
                                          const char * file, int line,
                                          const struct ggml_cl_breadcrumb * bc) {
    const struct ggml_cl_breadcrumb empty = GGML_CL_BREADCRUMB_INIT;
    char dst[32], s0[32], s1[32], res[32], dev[32];

    if (bc == NULL) {
        bc = &empty;
    }
    ggml_cl_format_bytes(dst, sizeof(dst), bc->dst);
    ggml_cl_format_bytes(s0, sizeof(s0), bc->src0);
    ggml_cl_format_bytes(s1, sizeof(s1), bc->src1);
    ggml_cl_format_bytes(res, sizeof(res), bc->resident);
    ggml_cl_format_bytes(dev, sizeof(dev), bc->device_total);

    return snprintf(out, out_sz, "%s error %d at %s:%d | op=%s dst=%s src0=%s src1=%s resident=%s device=%s",
                    expr ? expr : "(no call recorded)", err, file ? file : "(no file)", line,
                    (bc->op && bc->op[0]) ? bc->op : GGML_CL_BREADCRUMB_NO_OP,
                    dst, s0, s1, res, dev);
}

#endif // GGML_OPENCL_CL_ERROR_H
