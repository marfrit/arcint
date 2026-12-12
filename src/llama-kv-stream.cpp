// KV streaming, increment I2: the page map, the host store, eviction/write-back
// and the page table. See llama-kv-stream.h for what this build leaves to
// I3/I5 (the copier/publisher threads, the copy queue, the sync flags, the
// backend probe).

#include "llama-kv-stream.h"
#include "llama-impl.h"   // LLAMA_LOG_INFO: the per-request stream line (0129b)

#include <algorithm>
#include <cstring>
#include <stdexcept>

uint32_t llama_kv_stream::slots_for(size_t bytes, size_t bytes_per_cell) {
    return (uint32_t) std::min<size_t>(bytes/(bytes_per_cell*page_size), UINT32_MAX);
}

llama_kv_stream::llama_kv_stream(const std::vector<layer> & layers, uint32_t n_slots, uint32_t n_ring,
        uint32_t kv_size, ggml_backend_buffer_type_t buft) :
        layers(layers), n_slots(n_slots), kv_size(kv_size),
        n_pages((kv_size + page_size - 1)/page_size), buft(buft) {
    if (layers.empty()) throw std::runtime_error("llama_kv_stream: no attention layer");

    page_slot.assign(n_pages, -1);
    slot_page.assign(n_slots, -1);
    page_ring.assign(n_pages, -1);
    dirty.assign(n_pages, 0);
    saved.assign(n_pages, 0);

    // the host store: a K and a V tensor per attention layer, [n_embd_gqa,
    // page_size, n_pages]; on OpenCL in USM host memory (the backend's
    // set_alloc_host entry point), on a CPU buffer type in host memory
    host_t.assign(layers.size()*2, nullptr);
    {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto set_alloc_host = reg ? (void (*)(bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_set_alloc_host") : nullptr;
        slices_set = reg ? (decltype(slices_set)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_set_tensor_slices") : nullptr;
        slices_get = reg ? (decltype(slices_get)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_opencl_get_tensor_slices") : nullptr;
        const bool gpu = dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        if (gpu && set_alloc_host == nullptr) {
            throw std::runtime_error("llama_kv_stream: the device lacks the USM host allocation entry point; "
                                     "a host store on the card would not stream");
        }
        ggml_init_params hp = { (size_t) (2*layers.size() + 1)*ggml_tensor_overhead(), nullptr, true };
        host_ctx.reset(ggml_init(hp));
        if (!host_ctx) throw std::runtime_error("llama_kv_stream: no host store context");
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            const layer & l = layers[ikv];
            host_t[ikv*2 + 0] = ggml_new_tensor_3d(host_ctx.get(), l.k->type, l.k->ne[0], page_size, n_pages);
            host_t[ikv*2 + 1] = ggml_new_tensor_3d(host_ctx.get(), l.v->type, l.v->ne[0], page_size, n_pages);
            ggml_format_name(host_t[ikv*2 + 0], "kv_stream_host_k%zu", ikv);
            ggml_format_name(host_t[ikv*2 + 1], "kv_stream_host_v%zu", ikv);
        }
        plan_t = ggml_new_tensor_2d(host_ctx.get(), GGML_TYPE_I32, n_pages, 1);
        ggml_set_name(plan_t, "kv_stream_plan");
        if (set_alloc_host) set_alloc_host(true);
        host_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(host_ctx.get(), buft));
        if (set_alloc_host) set_alloc_host(false);
        if (!host_buf) throw std::runtime_error("llama_kv_stream: failed to allocate the host store");
        ggml_backend_buffer_clear(host_buf.get(), 0);
    }

    alloc_slots((int64_t) n_ring*page_size);
}

llama_kv_stream::~llama_kv_stream() = default;

void llama_kv_stream::alloc_slots(int64_t rows) {
    slots_buf.reset();
    ggml_init_params params = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    slots_ctx.reset(ggml_init(params));
    if (!slots_ctx) throw std::runtime_error("llama_kv_stream: no slot context");

    for (int s = 0; s < 2; ++s) {
        slots[s].k = ggml_new_tensor_2d(slots_ctx.get(), layers[0].k->type, layers[0].k->ne[0], rows);
        slots[s].v = ggml_new_tensor_2d(slots_ctx.get(), layers[0].v->type, layers[0].v->ne[0], rows);
        ggml_format_name(slots[s].k, "kv_stream_slot_k%d", s);
        ggml_format_name(slots[s].v, "kv_stream_slot_v%d", s);
    }
    slots_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(slots_ctx.get(), buft));
    if (!slots_buf) throw std::runtime_error("llama_kv_stream: failed to allocate the ring slots");
    ggml_backend_buffer_clear(slots_buf.get(), 0);
}

size_t llama_kv_stream::row_size(int32_t ikv, bool is_v) const {
    const ggml_tensor * t = is_v ? layers[ikv].v : layers[ikv].k;
    return ggml_row_size(t->type, t->ne[0]);
}

void llama_kv_stream::host_set_page(int32_t ikv, bool is_v, uint32_t page, const void * src) {
    ggml_tensor * t = is_v ? host_t[(size_t) ikv*2 + 1] : host_t[(size_t) ikv*2 + 0];
    if (slices_set) {
        slices_set(t, src, (int64_t) page, 1);
    } else {
        ggml_backend_tensor_set(t, src, (size_t) page*t->nb[2], (size_t) t->nb[2]);
    }
}

void llama_kv_stream::host_get_page(int32_t ikv, bool is_v, uint32_t page, void * dst) const {
    ggml_tensor * t = is_v ? host_t[(size_t) ikv*2 + 1] : host_t[(size_t) ikv*2 + 0];
    if (slices_get) {
        slices_get(t, dst, (int64_t) page, 1);
    } else {
        ggml_backend_tensor_get(t, dst, (size_t) page*t->nb[2], (size_t) t->nb[2]);
    }
}

void llama_kv_stream::zero_host(uint32_t page) {
    // a page nobody wrote is masked in attention, but must not hold NaNs (0*NaN
    // in P*V would poison a row)
    std::vector<char> zero(page_bytes((int32_t) layers.size() - 1, false));
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        for (bool is_v : { false, true }) {
            zero.assign(page_bytes((int32_t) ikv, is_v), 0);
            host_set_page((int32_t) ikv, is_v, page, zero.data());
        }
    }
    saved[page] = 1;
}

void llama_kv_stream::assign(uint32_t page, uint32_t slot) {
    GGML_ASSERT(page_slot[page] < 0 && slot_page[slot] < 0);

    page_slot[page] = (int32_t) slot;
    slot_page[slot] = (int32_t) page;
    dirty[page] = 0;
    layout_id++;

    if (saved[page]) {
        // a page returning to the pool is read back: synchronous here, a copy on
        // the second queue with an event in step two of I5
        std::vector<char> tmp;
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            for (bool is_v : { false, true }) {
                const size_t bytes = page_bytes((int32_t) ikv, is_v);
                tmp.resize(bytes);
                host_get_page((int32_t) ikv, is_v, page, tmp.data());
                ggml_backend_tensor_set(is_v ? layers[ikv].v : layers[ikv].k, tmp.data(),
                        (size_t) slot*bytes, bytes);
            }
        }
    }
}

void llama_kv_stream::evict(uint32_t page) {
    const int32_t slot = page_slot[page];
    GGML_ASSERT(slot >= 0);

    if (dirty[page]) {
        // an evicted page with writes goes back to the host store: exact bytes
        // (integrity, DESIGN section 3.4)
        std::vector<char> tmp;
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            for (bool is_v : { false, true }) {
                const size_t bytes = page_bytes((int32_t) ikv, is_v);
                tmp.resize(bytes);
                ggml_backend_tensor_get(is_v ? layers[ikv].v : layers[ikv].k, tmp.data(),
                        (size_t) slot*bytes, bytes);
                host_set_page((int32_t) ikv, is_v, page, tmp.data());
            }
        }
        saved[page] = 1;
        dirty[page] = 0;
    }

    page_slot[page] = -1;
    slot_page[slot] = -1;
    layout_id++;
}

void llama_kv_stream::prepare(const std::vector<uint32_t> & cells, uint32_t n_kv) {
    GGML_ASSERT(n_kv % page_size == 0);
    const uint32_t n_att = std::min(n_kv/page_size, n_pages);

    std::vector<uint8_t> written(n_pages, 0);
    for (uint32_t c : cells) written[c/page_size] = 1;

    if (debug_rotate) {
        rotation++;
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (page_slot[p] >= 0) evict(p);
        }
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (p < n_att || written[p]) assign(p, (p + rotation) % n_slots);
        }
    } else {
        uint32_t free_slot = 0;
        auto next_free = [&]() {
            while (free_slot < n_slots && slot_page[free_slot] >= 0) free_slot++;
            return free_slot;
        };

        // the written pages are resident: evict the oldest other page when there
        // is no free slot
        for (uint32_t p = 0; p < n_pages; ++p) {
            if (!written[p] || page_slot[p] >= 0) continue;
            uint32_t slot = next_free();
            if (slot == n_slots) {
                uint32_t victim = 0;
                while (victim < n_pages && (page_slot[victim] < 0 || written[victim])) victim++;
                GGML_ASSERT(victim < n_pages && "llama_kv_stream: the pool is smaller than a ubatch");
                slot = (uint32_t) page_slot[victim];
                evict(victim);
            }
            assign(p, slot);
        }

        // free slots take the newest attended pages
        for (uint32_t p = n_att; p-- > 0 && next_free() < n_slots; ) {
            if (page_slot[p] < 0) assign(p, next_free());
        }
    }

    for (uint32_t c : cells) dirty[c/page_size] = 1;

    // the attended pages that are not resident stream: packed at the start of
    // the layer's slot (their logical order across the attended pages)
    std::fill(page_ring.begin(), page_ring.end(), -1);
    n_streamed = 0;
    for (uint32_t p = 0; p < n_att; ++p) {
        if (page_slot[p] >= 0) continue;
        if (!saved[p]) zero_host(p);
        page_ring[p] = (int32_t) n_streamed++;
    }

    GGML_ASSERT((int64_t) n_streamed*page_size <= slots[0].k->ne[1]);

    // 0129b: at most two lines per request (window 275b counted 54: one per ubatch) --
    // the request's first ubatch, and the first one whose pages actually stream, so a
    // window can tell which depths streamed. clear() resets both.
    if (!logged_first || (n_streamed > 0 && !logged_stream)) {
        logged_first  = true;
        logged_stream = n_streamed > 0;
        const uint32_t moved = n_streamed*layers.size()*2;
        // 0129r: the last ubatch's counts are kept every prepare() (not only when a line
        // prints), so request_end() always has this request's numbers
        att_last = n_att;
        streamed_last = n_streamed;
        // 0129g: attended/resident-attended/streamed for THIS request's prefix, so the
        // pool arithmetic is checkable (window 281 read "1023 of 1024 resident" over the
        // whole context, which counts pages nobody attends), plus the context totals
        const uint32_t res_att = n_att - n_streamed;
        LLAMA_LOG_WARN("%s: KV streaming: attended %u pages, %u resident, %u streamed, %u page moves this request"
                " (%u ring rows; context: %u of %u pages resident)\n",
                __func__, n_att, res_att, n_streamed, moved, n_streamed, n_pages - n_streamed, n_pages);
    }

    // the plan: the ring row of each streamed page, -1 for a resident one. The
    // slots are filled per layer just before that layer's attention (copy_layer,
    // or the OpenCL FA dispatch), so no two layers share a slot's content at the
    // time of their attention
    {
        std::vector<int32_t> pl(n_pages, -1);
        for (uint32_t p = 0; p < n_pages; ++p) pl[p] = page_ring[p];
        ggml_backend_tensor_set(plan_t, pl.data(), 0, (size_t) n_pages*sizeof(int32_t));
    }
}

int64_t llama_kv_stream::row(uint32_t cell) const {
    const int32_t slot = page_slot[cell/page_size];
    GGML_ASSERT(slot >= 0);
    return (int64_t) slot*page_size + cell % page_size;
}

void llama_kv_stream::set_input_pages(ggml_tensor * dst) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->ne[1] == (int64_t) layers.size());

    std::vector<int32_t> row((size_t) dst->ne[0], -1);
    for (int64_t p = 0; p < dst->ne[0]; ++p) {
        GGML_ASSERT(page_slot[p] >= 0 || page_ring[p] >= 0);
        row[(size_t) p] = page_slot[p] >= 0 ? page_slot[p] : -1 - page_ring[p];
    }
    // 0129c: window 275b's dump read an all-zero table while the stream said pages sit
    // in slots -- a write through dst->data only lands when the tensor sits in host
    // memory, and the scheduler may place a graph input in the backend's device buffer.
    if (ggml_backend_buffer_is_host(dst->buffer)) {
        int32_t * data = (int32_t *) dst->data;
        for (int64_t l = 0; l < dst->ne[1]; ++l) std::copy(row.begin(), row.end(), data + l*dst->ne[0]);
    } else {
        std::vector<int32_t> all(row.size()*(size_t) dst->ne[1]);
        for (int64_t l = 0; l < dst->ne[1]; ++l) std::copy(row.begin(), row.end(), all.begin() + l*dst->ne[0]);
        ggml_backend_tensor_set(dst, all.data(), 0, all.size()*sizeof(int32_t));
    }
}

std::vector<llama_kv_stream::run> llama_kv_stream::runs(uint32_t n_kv) const {
    std::vector<run> res;
    for (uint32_t p = 0; p < std::min(n_kv/page_size, n_pages); ++p) {
        const int32_t slot = page_slot[p];
        if (slot < 0) continue; // streamed
        if (!res.empty() && res.back().page + res.back().n == p && res.back().slot + res.back().n == (uint32_t) slot) {
            res.back().n++;
        } else {
            res.push_back({ p, (uint32_t) slot, 1 });
        }
    }
    return res;
}

// 0129m: window 284's served log held no request-end line and two prepare lines over seven
// requests: clear() is not the call a served request ends with. The cache's seq_rm releases
// the sequence's cells, so that is where the request's last counts are logged; clear() prints
// through it too (a cleared cache was a request's end as well).
// 0129w: the OpenCL backend's request totals (weak: a build without that backend links)
extern "C" void ggml_backend_opencl_fa_paged_summary(void) __attribute__((weak));

void llama_kv_stream::request_end() {
    // 0129r: unconditional. 0129m gated this on logged_first, and a served request that
    // streams after one already logged leaves that flag set -- its own prepare() line is
    // silent too -- so the line never printed (window 288: zero). The counts are kept by
    // every prepare() now.
    const uint32_t moved = streamed_last*layers.size()*2;
    LLAMA_LOG_WARN("%s: KV streaming (request end): attended %u pages, %u resident, %u streamed, "
            "%u page moves this request (%u ring rows; context: %u of %u pages resident)\n",
            __func__, att_last, att_last - streamed_last, streamed_last, moved, streamed_last,
            n_pages - n_streamed, n_pages);
    logged_first = logged_stream = false;
    if (ggml_backend_opencl_fa_paged_summary) ggml_backend_opencl_fa_paged_summary();
}

void llama_kv_stream::clear() {
    page_slot.assign(n_pages, -1);
    slot_page.assign(n_slots, -1);
    page_ring.assign(n_pages, -1);
    dirty.assign(n_pages, 0);
    saved.assign(n_pages, 0);
    // 0129i: one line per request for its LAST ubatch too -- the cache clears pages at a
    // new request's start, so the previous request's final counts are still here: the
    // 261k request never printed before (window 283 held two lines over seven requests)
    request_end();
    n_streamed = 0;
    logged_first = logged_stream = false;
    layout_id++;
}

void llama_kv_stream::get_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, void * dst) const {
    const size_t row = row_size(ikv, is_v);
    ggml_tensor * pool = is_v ? layers[ikv].v : layers[ikv].k;

    for (uint32_t c = c0; c < c1; ) {
        const uint32_t page = c/page_size;
        const uint32_t n    = std::min(c1, (page + 1)*page_size) - c;
        char * out = (char *) dst + (size_t) (c - c0)*row;
        if (page_slot[page] >= 0) {
            ggml_backend_tensor_get(pool, out, (size_t) (page_slot[page]*page_size + c % page_size)*row, n*row);
        } else if (saved[page]) {
            std::vector<char> tmp(page_bytes(ikv, is_v));
            host_get_page(ikv, is_v, page, tmp.data());
            memcpy(out, tmp.data() + (size_t) (c % page_size)*row, n*row);
        } else {
            memset(out, 0, n*row);
        }
        c += n;
    }
}

void llama_kv_stream::set_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, const void * src) {
    const size_t row = row_size(ikv, is_v);
    ggml_tensor * pool = is_v ? layers[ikv].v : layers[ikv].k;

    for (uint32_t c = c0; c < c1; ) {
        const uint32_t page = c/page_size;
        const uint32_t n    = std::min(c1, (page + 1)*page_size) - c;
        const char * in = (const char *) src + (size_t) (c - c0)*row;
        if (page_slot[page] >= 0) {
            ggml_backend_tensor_set(pool, in, (size_t) (page_slot[page]*page_size + c % page_size)*row, n*row);
            dirty[page] = 1;
        } else {
            if (!saved[page]) zero_host(page);
            std::vector<char> tmp(page_bytes(ikv, is_v));
            host_get_page(ikv, is_v, page, tmp.data());
            memcpy(tmp.data() + (size_t) (c % page_size)*row, in, n*row);
            host_set_page(ikv, is_v, page, tmp.data());
        }
        c += n;
    }
}
