#pragma once

// KV streaming, increment I2 (docs/campaigns/kv-streaming-design.md section 5):
// the page map, the host store, eviction/write-back and the table. The
// mechanism follows llama.cpp's adaptive-KV-stream fork (src/llama-kv-stream.h
// there), restricted to what a device-free test can drive:
//  - no copier or publisher thread, no copy engine, no ready/consumed flags:
//    page moves into the pool are synchronous tensor writes/reads on the owning
//    backend; the streamed pages are copied into the two ring slots per attention
//    layer, on the in-order compute queue immediately before that layer's kernel
//    (OpenCL FA dispatch, patch 0123zzzzz3). Step one of I5 is correct but not
//    hidden; the second queue, events and the kernel-side wait are step two;
//  - slots are sized by the caller (n_ring pages), not by a probe of the
//    backend's paged attention (I3 adds the probe and the packed sizing).
// What does not change: pages of page_size cells, a pool of resident pages, a
// host store of the rest, the written pages always resident, the oldest page
// evicted to a write-back, a page returning to the pool read back, the page
// table [n_kv/page_size, n_layer] with -1-ring for a streamed page, and the
// runs of consecutive pages for a gather form.
//
// The pool tensors are the KV cache's (a layer's K and V, [n_embd_gqa,
// n_slots*page_size]); the host store is one USM host-memory K and V tensor per
// attention layer, [n_embd_gqa, page_size, n_pages] (GGUF blocks, one slice a
// page), and the plan is a USM host I32 [n_pages]: the ring row of a streamed
// page, -1 for a resident one. On a CPU buffer type the same class runs on host
// memory, so a device-free test drives it.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

class llama_kv_stream {
public:
    static constexpr uint32_t page_size = 256;

    // a pool tensor of one attention layer: [n_embd_gqa, n_slots*page_size]
    struct layer {
        ggml_tensor * k;
        ggml_tensor * v;
    };

    // a run of logical pages held by consecutive pool slots
    struct run {
        uint32_t page;
        uint32_t slot;
        uint32_t n;
    };

    // n_ring: the pages each device slot holds (the streamed pages of a ubatch,
    // packed); kv_size: cells of the sequence, so n_pages = ceil(kv_size/256)
    llama_kv_stream(const std::vector<layer> & layers, uint32_t n_slots, uint32_t n_ring, uint32_t kv_size,
            ggml_backend_buffer_type_t buft);
    ~llama_kv_stream();

    // pool pages that fit in `bytes` when a cell takes bytes_per_cell
    static uint32_t slots_for(size_t bytes, size_t bytes_per_cell);

    // a ubatch writes `cells` and attends [0, n_kv): place the pages, write back
    // the evicted ones, read back the returning ones, pack the attended pages that
    // are not resident into ring rows, and fill the plan. The ring slots are filled
    // per attention layer, just before that layer's kernel (copy_layer below or the
    // OpenCL FA dispatch), never for every layer up front
    void prepare(const std::vector<uint32_t> & cells, uint32_t n_kv);


    // pool row of a cell whose page is resident
    int64_t row(uint32_t cell) const;

    // whether a logical page is resident in the pool
    bool resident(uint32_t page) const { return page < page_slot.size() && page_slot[page] >= 0; }

    // the current ubatch attends pages that are not resident
    bool synced() const { return n_streamed > 0; }

    // page table input: I32 [n_kv/page_size, n_layer], slots of resident pages,
    // -1 - ring index of streamed ones; needs a host buffer
    void set_input_pages(ggml_tensor * dst) const;

    // the attended resident pages as runs, for a gather built into a graph
    std::vector<run> runs(uint32_t n_kv) const;

    // the host store of a layer: [n_embd_gqa, page_size, n_pages] in GGUF blocks
    ggml_tensor * host_k(int32_t ikv) const { return host_t[(size_t) ikv*2 + 0]; }
    ggml_tensor * host_v(int32_t ikv) const { return host_t[(size_t) ikv*2 + 1]; }
    // the plan: I32 [n_pages], the ring row of each streamed page or -1 (filled by prepare)
    ggml_tensor * plan() const { return plan_t; }

    // device slot of layer ikv (two slots, alternating by layer parity)
    ggml_tensor * slot_k(int32_t ikv) const { return slots[ikv % 2].k; }
    ggml_tensor * slot_v(int32_t ikv) const { return slots[ikv % 2].v; }

    // changes whenever a page moves; a graph built around the layout is not reused
    uint64_t layout() const { return layout_id; }

    // forget every page (the cache was cleared); pages that were written stay in
    // the host store only if they were written back first
    void clear();
    void request_end();   // 0129m: the served path clears a request through seq_rm, not clear()

    uint32_t n_pool() const { return n_slots; }
    uint32_t n_ring() const { return slots[0].k ? (uint32_t) (slots[0].k->ne[1]/page_size) : 0; }
    uint32_t n_context_pages() const { return (uint32_t) page_slot.size(); }
    uint32_t n_streamed_pages() const { return n_streamed; }

    // rows [c0, c1) of layer ikv, wherever they live; for state save/restore and
    // for a test's integrity probe. The backend must be idle.
    void get_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, void * dst) const;
    void set_rows(int32_t ikv, bool is_v, uint32_t c0, uint32_t c1, const void * src);

    // the fork's debug rotation: every resident page goes through the host store
    // into a rotated slot before every ubatch (the streamed-pages path by force)
    void set_debug_rotate(bool on) { debug_rotate = on; }

private:
    void alloc_slots(int64_t rows);
    size_t row_size(int32_t ikv, bool is_v) const;
    size_t page_bytes(int32_t ikv, bool is_v) const { return page_size*row_size(ikv, is_v); }
    // host store page access: slices through the OpenCL host-memory entry points
    // (a USM tensor has no host data pointer), tensor reads/writes on a CPU buffer
    void host_set_page(int32_t ikv, bool is_v, uint32_t page, const void * src);
    void host_get_page(int32_t ikv, bool is_v, uint32_t page, void * dst) const;

    void assign(uint32_t page, uint32_t slot);
    void evict(uint32_t page);
    void zero_host(uint32_t page);

    const std::vector<layer> layers;
    uint32_t       n_slots;
    const uint32_t kv_size;
    const uint32_t n_pages;

    ggml_backend_buffer_type_t buft;

    // host store: per layer a K and a V tensor, [n_embd_gqa, page_size, n_pages];
    // in USM host memory on OpenCL, host memory on a CPU buffer type
    std::vector<ggml_tensor *> host_t;
    ggml_context_ptr           host_ctx;
    ggml_backend_buffer_ptr    host_buf;
    ggml_tensor *              plan_t = nullptr;

    // the backend's slice entry points (OpenCL: USM reads/writes), null elsewhere
    void (*slices_set)(ggml_tensor *, const void *, int64_t, int64_t) = nullptr;
    void (*slices_get)(const ggml_tensor *, void *, int64_t, int64_t) = nullptr;

    ggml_context_ptr        slots_ctx;
    ggml_backend_buffer_ptr slots_buf;
    layer                   slots[2] = {};

    std::vector<int32_t> page_slot; // pool slot of a page, -1 if not resident
    std::vector<int32_t> slot_page; // page a slot holds, -1 if free
    std::vector<int32_t> page_ring; // ring index of a streamed page in this ubatch
    std::vector<uint8_t> dirty;     // a resident page written since it was loaded
    std::vector<uint8_t> saved;     // the host store holds the page

    uint64_t layout_id  = 0;
    uint32_t n_streamed = 0;
    // 0129b: one line per request, not per ubatch (window 275b saw 54): the request's
    // first ubatch, and the first ubatch whose pages actually stream
    bool     logged_first = false;
    bool     logged_stream = false;
    uint32_t att_last = 0, streamed_last = 0;   // 0129i: the last prepared ubatch, for the request-end line
    uint32_t rotation   = 0;
    bool     debug_rotate = false;
};
