// 0209: writes through a VIEW of a non-weights OpenCL tensor (a KV cache's stream views).
//
// llama_kv_cache::state_read_data writes K / V through ggml_view_2d views of the cache tensors. Before
// 0209 the OpenCL set_tensor returned for a q8_0 / q4_0 view without writing (a checkpoint resume at
// q8_0 / q4_0 K/V restored the cells' metadata and none of their bytes), and the generic (f16 / f32)
// and bf16 writes ignored view_offs (a view at view_offs != 0, a KV stream s > 0, was written at its
// base's start). This test, on the card:
//   1. per type (q8_0, q4_0, f16, bf16), a tensor in a non-weights buffer that is never set whole (so a
//      q8_0 / q4_0 one is never split into scales and quants), filled with a known byte and read whole;
//      two views of distinct row ranges (both at view_offs != 0) written whole, one partial write at an
//      offset inside a view; each view read back byte-exact right after its write (a staged,
//      asynchronous write followed by a read must see it), and the base read whole: the written rows
//      hold the data, every other row what it held before (the write's offset and the read's agree);
//      once with views below the 4 MiB staging bound (the USM ring) and once with a view above it (the
//      blocking clEnqueueWriteBuffer);
//   2. per type q8_0 / q4_0, a tensor set whole first (split, as test-backend-ops' sources are), then a
//      view written twice: since 0231 the write is performed, into the base's scales and quants (the base
//      read whole holds the view's rows and, elsewhere, the whole write) and no warning is logged;
//   3. (0231) per type q8_0 / q4_0, the KV shape: a base [4096, 64] set whole (split), then rows 8..15
//      written through a ggml_view_2d in two ranges, the second at an offset inside the view (as a
//      restore writes a stream view's cell ranges): the base read whole holds the second write in rows
//      8..15 and the first write in every other row, and no warning is logged.
//   4. (0231) per type q8_0 / q4_0, once in a non-weights and once in a weights buffer: a base set whole
//      twice. The second whole write goes into the planes (a split base is not converted again) and the
//      base reads back the second write. Run after 3: before 0231 the second write went to the conversion
//      with the split extra read as the plain one (an abort or wrong bytes).
//   5. (0231) per type q8_0 / q4_0, a base set whole (split), then re-initialised in the same buffer
//      without a reset (a fresh plain extra) and set whole again: the second write converts it, not into
//      planes it no longer has. Run last: without 0231's init_tensor erase this FAILs (or aborts).
// 88 cases.
// Every read in 2 and 3 goes through the BASE: get_tensor of a view of a split base ignores view_offs.
// The red: before 0209, every q8_0 / q4_0 view read in 1 shows the fill byte, the f16 / bf16 base read
// shows view a's data at row 0, and 2 logs nothing. Before 0231 (0209 to 0230), 2 and 3 read the first
// write back in every row and 2 logs the warning once a type.
//
// Needs an OpenCL device; not a ctest case (the recipe host has no card). Run by name:
//   test-opencl-kv-view-write [device name, default GPUOpenCL]
// One line "test-opencl-kv-view-write: PASS (N cases)" or "... FAIL (k of N cases failed)"; exit 1 on
// FAIL. A run with zero cases is a FAIL. The default device name (GPUOpenCL) absent is a SKIP
// (`SKIP: no OpenCL device`, exit 77); an explicitly named device that is absent is a FAIL, exit 1.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_cases  = 0;
static int g_failed = 0;

static void report(bool ok, const std::string & what) {
    ++g_cases;
    if (!ok) {
        ++g_failed;
    }
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// the logger: count the 0209 warning per type, pass every line through
static int g_warn_q8_0 = 0;
static int g_warn_q4_0 = 0;

static void log_cb(ggml_log_level level, const char * text, void * /*user*/) {
    if (level == GGML_LOG_LEVEL_WARN && std::strstr(text, "a view write into a split q8_0/q4_0 tensor was not performed")) {
        if (std::strstr(text, "type q8_0")) {
            ++g_warn_q8_0;
        } else if (std::strstr(text, "type q4_0")) {
            ++g_warn_q4_0;
        }
    }
    std::fputs(text, stderr);
}

// n bytes of data for `type`, never all equal to the fill. bf16 is stored as f16 on the card, so its
// values are small integers (exact in f16, so the read back is byte-exact).
static std::vector<uint8_t> pattern(ggml_type type, size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t x = seed * 2654435761u + 12345u;
    if (type == GGML_TYPE_BF16) {
        for (size_t i = 0; i + 1 < n; i += 2) {
            x = x * 1664525u + 1013904223u;
            const ggml_bf16_t b = ggml_fp32_to_bf16((float) ((int) (x >> 24) - 128));
            std::memcpy(v.data() + i, &b, 2);
        }
        return v;
    }
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = (uint8_t) (x >> 24);
        if (v[i] == 0xA5) {   // never the fill byte, so a dropped write cannot pass by chance
            v[i] = 0x5A;
        }
    }
    return v;
}

static const uint8_t FILL = 0xA5;
static const size_t  STAGE_MAX = 4u << 20;   // ggml_cl_stage_write's bound

// 1: the never-split tensor. big: view a is larger than the staging bound.
static void case_plain(ggml_backend_t backend, ggml_type type, bool big) {
    const std::string tn = std::string(ggml_type_name(type)) + (big ? " big" : " small");
    const int64_t ne0  = big ? 4096 : 256;
    const size_t  row  = ggml_row_size(type, ne0);
    const int64_t r_a  = 2;
    const int64_t n_a  = big ? (int64_t) (STAGE_MAX / row) + 64 : 4;
    const int64_t r_b  = r_a + n_a + 3;
    const int64_t n_b  = 3;
    const int64_t rows = r_b + n_b + 4;

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_tensor * base  = ggml_new_tensor_2d(ctx, type, ne0, rows);
    ggml_set_name(base, ("kv_" + std::string(ggml_type_name(type))).c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        report(false, tn + " plain: buffer allocation");
        ggml_free(ctx);
        return;
    }
    report(ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS, tn + " plain: the buffer is not a weights buffer");
    ggml_backend_buffer_clear(buf, FILL);

    ggml_init_params vp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    ggml_tensor * va = ggml_view_2d(vctx, base, ne0, n_a, row, r_a * row);
    ggml_tensor * vb = ggml_view_2d(vctx, base, ne0, n_b, row, r_b * row);
    ggml_set_name(va, "view_a");
    ggml_set_name(vb, "view_b");
    report(ggml_backend_view_init(va) == GGML_STATUS_SUCCESS && ggml_backend_view_init(vb) == GGML_STATUS_SUCCESS,
           tn + " plain: view init");
    report(!big || ggml_nbytes(va) > STAGE_MAX, tn + " plain: view a is above the staging bound (" +
                                                  std::to_string(ggml_nbytes(va)) + " bytes)");

    std::vector<uint8_t> expect(ggml_nbytes(base));
    ggml_backend_tensor_get(base, expect.data(), 0, expect.size());   // what the fill reads back as

    const std::vector<uint8_t> d1 = pattern(type, ggml_nbytes(va), 1 + type + 16 * big);
    ggml_backend_tensor_set(va, d1.data(), 0, d1.size());
    std::memcpy(expect.data() + r_a * row, d1.data(), d1.size());
    std::vector<uint8_t> got(ggml_nbytes(va));
    ggml_backend_tensor_get(va, got.data(), 0, got.size());
    report(got == d1, tn + " plain: view a written whole reads back byte-exact");

    const std::vector<uint8_t> d2 = pattern(type, ggml_nbytes(vb), 2 + type + 16 * big);
    ggml_backend_tensor_set(vb, d2.data(), 0, d2.size());
    std::memcpy(expect.data() + r_b * row, d2.data(), d2.size());
    got.assign(ggml_nbytes(vb), 0);
    ggml_backend_tensor_get(vb, got.data(), 0, got.size());
    report(got == d2, tn + " plain: view b reads back byte-exact");

    // a partial write inside view a: its second row (a cell range of a stream view)
    const std::vector<uint8_t> d3 = pattern(type, row, 3 + type + 16 * big);
    ggml_backend_tensor_set(va, d3.data(), row, row);
    std::memcpy(expect.data() + (r_a + 1) * row, d3.data(), d3.size());
    got.assign(ggml_nbytes(va), 0);
    ggml_backend_tensor_get(va, got.data(), 0, got.size());
    report(std::memcmp(got.data(), expect.data() + r_a * row, got.size()) == 0,
           tn + " plain: view a after the partial write reads back byte-exact");

    std::vector<uint8_t> all(ggml_nbytes(base));
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    int64_t bad_rows = 0, first_bad = -1;
    for (int64_t r = 0; r < rows; ++r) {
        if (std::memcmp(all.data() + r * row, expect.data() + r * row, row) != 0) {
            first_bad = first_bad < 0 ? r : first_bad;
            ++bad_rows;
        }
    }
    report(bad_rows == 0, tn + " plain: the base read whole: written rows hold the data, the rest what it held (" +
                              std::to_string(bad_rows) + " of " + std::to_string(rows) + " rows differ, first " +
                              std::to_string(first_bad) + ")");

    ggml_free(vctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// 2: the split tensor (set whole first): 0231 writes the view into the base's scales and quants
static void case_split(ggml_backend_t backend, ggml_type type) {
    const std::string tn = ggml_type_name(type);
    const int64_t NE0 = 256, ROWS = 16;

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_tensor * base  = ggml_new_tensor_2d(ctx, type, NE0, ROWS);
    ggml_set_name(base, ("split_" + tn).c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        report(false, tn + " split: buffer allocation");
        ggml_free(ctx);
        return;
    }
    const std::vector<uint8_t> d0 = pattern(type, ggml_nbytes(base), 10 + type);
    ggml_backend_tensor_set(base, d0.data(), 0, d0.size());   // whole: the base is split

    std::vector<uint8_t> all(ggml_nbytes(base));
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == d0, tn + " split: the whole write reads back byte-exact");

    ggml_init_params vp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    const size_t row = base->nb[1];
    ggml_tensor * v = ggml_view_2d(vctx, base, NE0, 2, row, 4 * row);
    ggml_set_name(v, ("split_" + tn + "_view").c_str());
    report(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS, tn + " split: view init");

    int & warned = type == GGML_TYPE_Q8_0 ? g_warn_q8_0 : g_warn_q4_0;
    const int before = warned;
    const std::vector<uint8_t> d4 = pattern(type, ggml_nbytes(v), 20 + type);
    ggml_backend_tensor_set(v, d4.data(), 0, d4.size());
    ggml_backend_tensor_set(v, d4.data(), 0, d4.size());

    // read back through the BASE (get_tensor of a view of a split base ignores view_offs)
    std::vector<uint8_t> expect = d0;
    std::memcpy(expect.data() + 4 * row, d4.data(), d4.size());
    all.assign(ggml_nbytes(base), 0);
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == expect, tn + " split: the view write is performed (the base read whole: rows 4 and 5 hold the "
                               "view's data, every other row the whole write)");
    report(warned - before == 0, tn + " split: no not-performed warning for two writes (" +
                                     std::to_string(warned - before) + ")");

    ggml_free(vctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// 3 (0231): the KV shape. A split base [4096, 64]; rows 8..15 written through a view in two ranges.
static void case_kv_split(ggml_backend_t backend, ggml_type type) {
    const std::string tn = ggml_type_name(type);
    const int64_t NE0 = 4096, ROWS = 64, R0 = 8, NR = 8;

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_tensor * base  = ggml_new_tensor_2d(ctx, type, NE0, ROWS);
    ggml_set_name(base, ("kvs_" + tn).c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        report(false, tn + " kv split: buffer allocation");
        ggml_free(ctx);
        return;
    }
    report(ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS, tn + " kv split: the buffer is not a weights buffer");
    const std::vector<uint8_t> d0 = pattern(type, ggml_nbytes(base), 30 + type);
    ggml_backend_tensor_set(base, d0.data(), 0, d0.size());   // whole, once: the base is split

    std::vector<uint8_t> all(ggml_nbytes(base));
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == d0, tn + " kv split: the whole write reads back byte-exact");

    ggml_init_params vp = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * vctx = ggml_init(vp);
    const size_t row = base->nb[1];
    ggml_tensor * v = ggml_view_2d(vctx, base, NE0, NR, row, R0 * row);
    ggml_set_name(v, ("kvs_" + tn + "_view").c_str());
    report(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS, tn + " kv split: view init");

    int & warned = type == GGML_TYPE_Q8_0 ? g_warn_q8_0 : g_warn_q4_0;
    const int before = warned;
    const std::vector<uint8_t> d5 = pattern(type, ggml_nbytes(v), 40 + type);
    const size_t half = (size_t) (NR / 2) * row;
    ggml_backend_tensor_set(v, d5.data(), 0, half);              // rows 8..11
    ggml_backend_tensor_set(v, d5.data() + half, half, half);    // rows 12..15: an offset inside the view

    // read back through the BASE (get_tensor of a view of a split base ignores view_offs)
    all.assign(ggml_nbytes(base), 0);
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    int64_t bad_written = 0, bad_rest = 0;
    for (int64_t r = 0; r < ROWS; ++r) {
        const bool written = r >= R0 && r < R0 + NR;
        const uint8_t * want = written ? d5.data() + (size_t) (r - R0) * row : d0.data() + (size_t) r * row;
        if (std::memcmp(all.data() + (size_t) r * row, want, row) != 0) {
            ++(written ? bad_written : bad_rest);
        }
    }
    report(bad_written == 0, tn + " kv split: rows 8..15 hold the second write (" + std::to_string(bad_written) +
                                 " of " + std::to_string(NR) + " rows differ)");
    report(bad_rest == 0, tn + " kv split: every other row holds the first write (" + std::to_string(bad_rest) +
                              " of " + std::to_string(ROWS - NR) + " rows differ)");
    report(warned - before == 0, tn + " kv split: no not-performed warning (" + std::to_string(warned - before) + ")");

    ggml_free(vctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// 4 (0231): a split base set whole a second time: into the planes, never a second conversion
static void case_rewhole(ggml_backend_t backend, ggml_type type, bool weights) {
    const std::string tn = std::string(ggml_type_name(type)) + (weights ? " weights" : " non-weights");
    const int64_t NE0 = 256, ROWS = 16;

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_tensor * base  = ggml_new_tensor_2d(ctx, type, NE0, ROWS);
    ggml_set_name(base, "rewhole");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        report(false, tn + " rewhole: buffer allocation");
        ggml_free(ctx);
        return;
    }
    if (weights) {
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    const std::vector<uint8_t> d0 = pattern(type, ggml_nbytes(base), 50 + type);
    const std::vector<uint8_t> d6 = pattern(type, ggml_nbytes(base), 60 + type);
    ggml_backend_tensor_set(base, d0.data(), 0, d0.size());   // whole: the base is split
    ggml_backend_tensor_set(base, d6.data(), 0, d6.size());   // whole again: into the planes

    std::vector<uint8_t> all(ggml_nbytes(base));
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == d6 && d6 != d0, tn + " rewhole: the base set whole twice reads back the second write");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// 5 (0231): a tensor set whole, re-initialised in the same buffer (a fresh plain extra, no reset), set whole again
static void case_reinit(ggml_backend_t backend, ggml_type type) {
    const std::string tn = ggml_type_name(type);
    const int64_t NE0 = 4096, ROWS = 64;

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx  = ggml_init(ip);
    ggml_tensor * base  = ggml_new_tensor_2d(ctx, type, NE0, ROWS);
    ggml_set_name(base, ("reinit_" + tn).c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        report(false, tn + " reinit: buffer allocation");
        ggml_free(ctx);
        return;
    }
    report(ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS, tn + " reinit: the buffer is not a weights buffer");
    const std::vector<uint8_t> dA = pattern(type, ggml_nbytes(base), 70 + type);
    const std::vector<uint8_t> dB = pattern(type, ggml_nbytes(base), 80 + type);
    ggml_backend_tensor_set(base, dA.data(), 0, dA.size());   // whole: the base is split

    std::vector<uint8_t> all(ggml_nbytes(base));
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == dA, tn + " reinit: the first whole write reads back byte-exact");

    // the same buffer, the same address, no reset: init_tensor installs a fresh plain extra
    report(ggml_backend_buffer_init_tensor(buf, base) == GGML_STATUS_SUCCESS, tn + " reinit: the tensor is re-initialised");

    ggml_backend_tensor_set(base, dB.data(), 0, dB.size());   // whole again: it must convert
    all.assign(ggml_nbytes(base), 0);
    ggml_backend_tensor_get(base, all.data(), 0, all.size());
    report(all == dB && dB != dA, tn + " reinit: after the re-init the base set whole reads back the second write");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    ggml_log_set(log_cb, nullptr);
    const char * name = argc > 1 ? argv[1] : "GPUOpenCL";

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (dev == nullptr) {
        if (argc > 1) {
            std::printf("test-opencl-kv-view-write: FAIL (no device named %s; 0 cases)\n", name);
            return 1;
        }
        std::printf("SKIP: no OpenCL device (no device named GPUOpenCL)\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::printf("test-opencl-kv-view-write: FAIL (device %s does not initialise; 0 cases)\n", name);
        return 1;
    }
    std::printf("device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        case_plain(backend, type, false);
        case_plain(backend, type, true);
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        case_split(backend, type);
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        case_kv_split(backend, type);
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {   // last: its red may abort
        case_rewhole(backend, type, false);
        case_rewhole(backend, type, true);
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {   // last: without the erase it FAILs or aborts
        case_reinit(backend, type);
    }
    ggml_backend_free(backend);

    if (g_cases == 0) {
        std::printf("test-opencl-kv-view-write: FAIL (0 cases)\n");
        return 1;
    }
    if (g_failed != 0) {
        std::printf("test-opencl-kv-view-write: FAIL (%d of %d cases failed)\n", g_failed, g_cases);
        return 1;
    }
    std::printf("test-opencl-kv-view-write: PASS (%d cases)\n", g_cases);
    return 0;
}
