// ggml-opencl-soa-route.h - 0230: which way set_tensor takes a write that reaches the q8_0 / q4_0 split conversion
// (after 0209's plain copy has taken the non-weights writes into a tensor that is not split). The conversion uploads
// the WHOLE tensor from the caller's data, so only a whole write of a whole, contiguous base may take it; a view
// keeps 0209's refusal, and a partial write (offset != 0 or size != the tensor's bytes) is refused too: it read past
// the caller's data and re-cut the split layout. A pure function (CPU-testable).
#pragma once

#include <cstddef>

enum ggml_cl_soa_route {
    GGML_CL_SOA_CONVERT        = 0,   // a whole write of a whole, contiguous base: convert (today's path)
    GGML_CL_SOA_REFUSE_VIEW    = 1,   // a view or a non-contiguous tensor: 0209's WARN, not performed
    GGML_CL_SOA_REFUSE_PARTIAL = 2,   // 0230: a partial write: WARN, not performed
    GGML_CL_SOA_PLANES         = 3,   // 0231: a range of a split base: written into its scales and quants
    GGML_CL_SOA_REFUSE_ALIGN   = 4,   // 0231: not whole blocks, or past the tensor: WARN, not performed
    GGML_CL_SOA_REFUSE_LAYOUT  = 5,   // 0231: the planes are not in block order (an Adreno layout): WARN, not performed
};

static inline ggml_cl_soa_route ggml_cl_soa_write_route(bool view_or_noncontiguous, size_t offset, size_t size,
                                                        size_t nbytes) {
    if (view_or_noncontiguous) return GGML_CL_SOA_REFUSE_VIEW;
#ifndef GGML_CL_SOA_ROUTE_RED
    if (offset != 0 || size != nbytes) return GGML_CL_SOA_REFUSE_PARTIAL;
#else
    (void) offset; (void) size; (void) nbytes;   // the red build: today's routing, a partial write converts
#endif
    return GGML_CL_SOA_CONVERT;
}

// 0231: the route of a write that reaches the q8_0 / q4_0 branch of set_tensor, with the tensor's state. A tensor
// whose base is not split keeps 0230's route unchanged (its first whole write converts). A split base is never
// converted again (the conversion reads the tensor's extra as the plain one, which it no longer is): a write of whole
// blocks inside the tensor is written into the base's scales and quants (PLANES). In a weights buffer only a whole
// write of the base is: a view keeps 0209's refusal, a partial write 0230's. In a non-weights buffer a partial write
// and a view are too, and a view that covers its whole base. blk = the type's block bytes (34 / 18), nbytes = the
// written tensor's bytes, base_nbytes = its base's, view_offs = the tensor's byte offset in its base. layout_plain =
// the planes hold the blocks in order (no Adreno transposed / no-shuffle layout in the build).
static inline ggml_cl_soa_route ggml_cl_soa_write_route2(bool weights, bool is_view, bool contiguous, bool base_split,
                                                         bool layout_plain, size_t view_offs, size_t offset, size_t size,
                                                         size_t nbytes, size_t base_nbytes, size_t blk) {
    const ggml_cl_soa_route r0230 = ggml_cl_soa_write_route(is_view || !contiguous, offset, size, nbytes);
    if (!base_split) return r0230;
    if (!contiguous) return GGML_CL_SOA_REFUSE_VIEW;
    if (weights && (is_view || offset != 0 || size != nbytes)) return r0230;   // REFUSE_VIEW / REFUSE_PARTIAL
    if (!layout_plain) return GGML_CL_SOA_REFUSE_LAYOUT;
    if (blk == 0 || (view_offs + offset) % blk != 0 || size % blk != 0 || offset + size > nbytes ||
        view_offs + offset + size > base_nbytes) {
        return GGML_CL_SOA_REFUSE_ALIGN;
    }
#ifndef GGML_CL_SOA_ROUTE2_RED
    return GGML_CL_SOA_PLANES;
#else
    return r0230;   // the red build: 0230's routing (REFUSE_VIEW / REFUSE_PARTIAL, a whole write CONVERT)
#endif
}
