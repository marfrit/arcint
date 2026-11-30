/* 0276: an independent device-launch counter for the Fusionator trace's card row C3 (LD_PRELOAD).
 *
 * The trace says which kernel a graph node launched and how often. That is only a completeness
 * claim if someone outside the backend counts the same calls: this library is interposed, so it
 * sees every clEnqueueNDRangeKernel, copy and fill the process makes, and it starts counting at the
 * moment the writer opens the trace file (fopen with a mode that starts with 'w' on the path the
 * knob names) - a launch before the first recorded graph is therefore not in its numbers either.
 *
 * It counts a call only when it returned CL_SUCCESS, by the kernel's own function name for a
 * launch and by the command name for a copy or a fill. At exit it writes FTRACE_CL_COUNT_OUT:
 *
 *   # cl_launch_count v1
 *   <name>\t<count>        (sorted bytewise)
 *   #total\t<n>
 *
 * or, if the trace file was never opened, "# cl_launch_count v1" and "#not-started".
 * tools/ftrace_launch_compare.py turns the two sides into the row's PASS or FAIL.
 *
 * Links only -ldl; the originals come from dlsym(RTLD_NEXT, ...). Compile-checked on the recipe
 * host (run A1); the card leg is the coordinator's.
 */
#define _GNU_SOURCE
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NAMES 256

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_started;
static unsigned long g_total;
static char g_names[MAX_NAMES][96];
static unsigned long g_counts[MAX_NAMES];
static int g_n;

static void note(const char * name) {
    int i;

    pthread_mutex_lock(&g_lock);
    if (!g_started) {
        pthread_mutex_unlock(&g_lock);
        return;
    }
    g_total++;
    for (i = 0; i < g_n; i++) {
        if (strcmp(g_names[i], name) == 0) {
            g_counts[i]++;
            pthread_mutex_unlock(&g_lock);
            return;
        }
    }
    if (i < MAX_NAMES) {
        snprintf(g_names[i], sizeof(g_names[i]), "%s", name);
        g_counts[i] = 1;
        g_n++;
    }
    pthread_mutex_unlock(&g_lock);
}

/* the writer opens the trace with fopen(path, "w") at the start of the first recorded graph */
static int watch(const char * path, const char * mode) {
    const char * want = getenv("GGML_OPENCL_FUSIONATOR_TRACE");

    if (!want || !want[0] || !path || !mode || mode[0] != 'w') {
        return 0;
    }
    if (strcmp(path, want) != 0) {
        return 0;
    }
    pthread_mutex_lock(&g_lock);
    g_started = 1;
    pthread_mutex_unlock(&g_lock);
    return 1;
}

static FILE * (*real_fopen)(const char *, const char *);
static FILE * (*real_fopen64)(const char *, const char *);
static cl_int (*real_ndrange)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                              const size_t *, cl_uint, const cl_event *, cl_event *);
static cl_int (*real_copy)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint,
                           const cl_event *, cl_event *);
static cl_int (*real_fill)(cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint,
                           const cl_event *, cl_event *);
static cl_int (*real_kernel_info)(cl_kernel, cl_kernel_info, size_t, void *, size_t *);

FILE * fopen(const char * path, const char * mode) {
    FILE * f;

    if (!real_fopen) {
        real_fopen = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen");
    }
    f = real_fopen(path, mode);
    if (f) {
        watch(path, mode);
    }
    return f;
}

FILE * fopen64(const char * path, const char * mode) {
    FILE * f;

    if (!real_fopen64) {
        real_fopen64 = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen64");
    }
    f = real_fopen64(path, mode);
    if (f) {
        watch(path, mode);
    }
    return f;
}

cl_int clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel, cl_uint dim,
                              const size_t * off, const size_t * global, const size_t * local,
                              cl_uint nw, const cl_event * wait, cl_event * event) {
    cl_int rc;

    if (!real_ndrange) {
        real_ndrange = (cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                   const size_t *, cl_uint, const cl_event *, cl_event *))
                       dlsym(RTLD_NEXT, "clEnqueueNDRangeKernel");
    }
    rc = real_ndrange(queue, kernel, dim, off, global, local, nw, wait, event);
    if (rc == CL_SUCCESS && kernel) {
        char name[96];

        if (!real_kernel_info) {
            real_kernel_info = (cl_int (*)(cl_kernel, cl_kernel_info, size_t, void *, size_t *))
                               dlsym(RTLD_NEXT, "clGetKernelInfo");
        }
        name[0] = '\0';
        if (real_kernel_info) {
            real_kernel_info(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name) - 1, name, NULL);
        }
        if (!name[0]) {
            snprintf(name, sizeof(name), "%s", "unknown-kernel");
        }
        note(name);
    }
    return rc;
}

cl_int clEnqueueCopyBuffer(cl_command_queue queue, cl_mem src, cl_mem dst, size_t so, size_t doff,
                           size_t cb, cl_uint nw, const cl_event * wait, cl_event * event) {
    cl_int rc;

    if (!real_copy) {
        real_copy = (cl_int (*)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint,
                                const cl_event *, cl_event *)) dlsym(RTLD_NEXT, "clEnqueueCopyBuffer");
    }
    rc = real_copy(queue, src, dst, so, doff, cb, nw, wait, event);
    if (rc == CL_SUCCESS) {
        note("clEnqueueCopyBuffer");
    }
    return rc;
}

cl_int clEnqueueFillBuffer(cl_command_queue queue, cl_mem buf, const void * pattern, size_t ps,
                           size_t off, size_t cb, cl_uint nw, const cl_event * wait, cl_event * event) {
    cl_int rc;

    if (!real_fill) {
        real_fill = (cl_int (*)(cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint,
                                const cl_event *, cl_event *)) dlsym(RTLD_NEXT, "clEnqueueFillBuffer");
    }
    rc = real_fill(queue, buf, pattern, ps, off, cb, nw, wait, event);
    if (rc == CL_SUCCESS) {
        note("clEnqueueFillBuffer");
    }
    return rc;
}

static int cmp(const void * x, const void * y) {
    const char * a = ((const char **) x)[0];
    const char * b = ((const char **) y)[0];

    return strcmp(a, b);
}

__attribute__((destructor)) static void dump(void) {
    const char * out = getenv("FTRACE_CL_COUNT_OUT");
    const char * rows[MAX_NAMES];
    int idx[MAX_NAMES];
    FILE * f;
    int i;

    if (!out || !out[0]) {
        return;
    }
    if (!real_fopen) {
        real_fopen = (FILE * (*)(const char *, const char *)) dlsym(RTLD_NEXT, "fopen");
    }
    f = real_fopen(out, "w");
    if (!f) {
        return;
    }
    fprintf(f, "# cl_launch_count v1\n");
    if (!g_started) {
        fprintf(f, "#not-started\n");
        fclose(f);
        return;
    }
    for (i = 0; i < g_n; i++) {
        rows[i] = g_names[i];
        idx[i] = i;
    }
    /* bytewise sort of the names, counts carried along */
    for (i = 0; i < g_n; i++) {
        int j;

        for (j = i + 1; j < g_n; j++) {
            if (cmp(&rows[j], &rows[i]) < 0) {
                const char * t = rows[i];
                int u = idx[i];

                rows[i] = rows[j];
                rows[j] = t;
                idx[i] = idx[j];
                idx[j] = u;
            }
        }
        fprintf(f, "%s\t%lu\n", rows[i], g_counts[idx[i]]);
    }
    fprintf(f, "#total\t%lu\n", g_total);
    fclose(f);
}
