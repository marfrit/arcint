#pragma OPENCL EXTENSION cl_khr_fp16 : enable

//------------------------------------------------------------------------------
// cpy
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// dst coordinates
//------------------------------------------------------------------------------
// A generic copy kernel writes element `n` of the source's flat order to the destination's
// rank-4 coordinates, n % ne0 etc. Xe has no 64-bit integer divider, so each of those divides
// compiles to a reciprocal and a correction sequence; splitting the ordinal once per element
// put four of them in the loop body. The host spells every destination divisor as a magic
// multiply (mul_hi(n, mul) >> sh, a shift when mul is 0, which a power of two uses) and the
// coordinates are carried across the elements a work item walks. cpy_dst_seed is the split,
// cpy_dst_advance the carry; ggml-opencl-cpy-coords.h mirrors both for the host's test.
static inline ulong cpy_div_magic(ulong n, ulong mul, uint sh) {
    return mul ? (mul_hi(n, mul) >> sh) : (n >> sh);
}

static inline void cpy_dst_seed(ulong n, int ne0, int ne1, int ne2,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2,
        ulong nb0, ulong nb1, ulong nb2, ulong nb3,
        uint * i0, uint * i1, uint * i2, uint * i3, ulong * off) {
    const ulong q1 = cpy_div_magic(n, m0, s0);
    const ulong q2 = cpy_div_magic(q1, m1, s1);
    const ulong q3 = cpy_div_magic(q2, m2, s2);
    *i0 = (uint) (n - q1 * (ulong) ne0);
    *i1 = (uint) (q1 - q2 * (ulong) ne1);
    *i2 = (uint) (q2 - q3 * (ulong) ne2);
    *i3 = (uint) q3;
    *off = (ulong) *i0 * nb0 + (ulong) *i1 * nb1 + (ulong) *i2 * nb2 + (ulong) *i3 * nb3;
}

static inline void cpy_dst_advance(uint step, int ne0, int ne1, int ne2,
        ulong nb0, ulong nb1, ulong nb2, ulong nb3,
        uint * i0, uint * i1, uint * i2, uint * i3, ulong * off) {
    // the next element this item walks is `step` ordinals further along
    *i0 += step;
    *off += (ulong) step * nb0;
    while (*i0 >= (uint) ne0) {
        *i0 -= (uint) ne0;
        *off += nb1 - (ulong) ne0 * nb0;      // the dim-0 column back to 0, dim 1 up by one
        *i1 += 1;
    }
    while (*i1 >= (uint) ne1) {
        *i1 -= (uint) ne1;
        *off += nb2 - (ulong) ne1 * nb1;
        *i2 += 1;
    }
    while (*i2 >= (uint) ne2) {
        *i2 -= (uint) ne2;
        *off += nb3 - (ulong) ne2 * nb2;
        *i3 += 1;
    }
}

kernel void kernel_cpy_f16_f16(
        global half * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    const int step = get_local_size(0);

    ulong n = (((ulong) i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}

kernel void kernel_cpy_f16_f32(
        global half * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {

    src0 = (global half*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    const int step = get_local_size(0);

    ulong n = (((ulong) i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const half * src = (global half *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}

kernel void kernel_cpy_f32_f16(
        global float * src0,
        ulong offset0,
        global half * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global half*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    const int step = get_local_size(0);

    ulong n = (((ulong) i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global half * out = (global half *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}

kernel void kernel_cpy_f32_f32(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    const int step = get_local_size(0);

    ulong n = (((ulong) i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}

#ifndef GGML_CL_NO_CPY_PACK
kernel void kernel_cpy_f32_f32_pack(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst = (global float*)((global char*)dst + offsetd);

    int lsz = get_local_size(0);
    int tpr = min(ne00, lsz);          // threads per row
    int rpw = lsz / tpr;               // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne01*ne02*ne03;
    if (row >= nrows) {
        return;
    }

    int i01 = row % ne01;
    int t   = row / ne01;
    int i02 = t % ne02;
    int i03 = t / ne02;

    ulong n = (ulong) row * ne00 + lane;
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = lane; i00 < ne00; i00 += tpr) {
        global const float * src = (global float *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global float * out = (global float *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(tpr, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}
#endif // GGML_CL_NO_CPY_PACK

// 0187: a (0,1)-swapped copy - the source's fastest dimension is dim 1 and the destination's is
// dim 0 - as a tiled transpose through local memory: reads coalesced over dim 1 (the source's
// fastest), writes coalesced over dim 0 (the destination's). A work-group is a 16 x 16 tile of
// (dim 0, dim 1); `reqd_work_group_size` keeps the tile barrier's threads present, and a partial
// tile on either edge (the bias table's 24 heads and 1,025 bins) is guarded per element.
// GGML_OPENCL_CPY_TRANSPOSE=1 selects it; with the knob unset the pack kernel runs as before.
#ifndef CPY_T_TILE
#define CPY_T_TILE 16
#endif
__attribute__((reqd_work_group_size(CPY_T_TILE, CPY_T_TILE, 1)))
kernel void kernel_cpy_f32_f32_t01(
        global const char * src_void, ulong offset0,
        global char * dst_void, ulong offsetd,
        int d0, int d1, int d23,                  // dst dim0, dim1, dims 2*3 flattened
        ulong s_nb0, ulong s_nb1, ulong s_nb2, ulong s_nb3,
        ulong d_nb1, ulong d_nb2, ulong d_nb3) {
    const int l0 = get_local_id(0);          // a dim-1 index while reading, dim 0 while writing
    const int l1 = get_local_id(1);          // the other way round
    const int gx = get_group_id(0);          // dim-1 tile
    const int gy = get_group_id(1);          // dim-0 tile
    const int gz = get_group_id(2);          // token (dims 2*3 flattened)
    if (gz >= d23) {
        return;
    }
    const int bin  = gx * CPY_T_TILE + l0;   // dim 1 (a row of the destination)
    const int head = gy * CPY_T_TILE + l1;   // dim 0 (a column)
    local float tile[CPY_T_TILE][CPY_T_TILE + 1];
    float v = 0.0f;
    if (bin < d1 && head < d0) {
        v = *(global const float *)(src_void + offset0 + gz * s_nb2 + (ulong) head * s_nb0 + (ulong) bin * s_nb1);
    }
    tile[l1][l0] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    // the transposed pairing: this thread writes the element the tile holds for
    // (dim 0 = gx*T + l0, dim 1 = gy*T + l1), i.e. the writes coalesce over dim 0
    const int bin_w  = gx * CPY_T_TILE + l1;
    const int head_w = gy * CPY_T_TILE + l0;
#ifdef CPY_T_RED
    const bool ok_w = bin_w < d1 - 1 && head_w < d0;   // the red case: the last dim-1 edge is lost
#else
    const bool ok_w = bin_w < d1 && head_w < d0;
#endif
    if (ok_w) {
        *(global float *)(dst_void + offsetd + gz * d_nb2 + (ulong) bin_w * d_nb1 + (ulong) head_w * sizeof(float)) = tile[l0][l1];
    }
}

// One launch for a run of K narrow strided copies that share their source and
// destination layouts and differ only in the byte offset: the recurrent-state
// rollback snapshots. One work item per (channel, seq) row writes all K windows.
kernel void kernel_cpy_f32_f32_run(
        global float * src0,
        ulong s0, ulong s1, ulong s2, ulong s3, ulong s4, ulong s5, ulong s6, ulong s7,
        global float * dst,
        ulong d0, ulong d1, ulong d2, ulong d3, ulong d4, ulong d5, ulong d6, ulong d7,
        int ne00,
        int ne01,
        int ne02,
        ulong nbs1,
        ulong nbs2,
        ulong nbd1,
        int k
) {
    ulong soff[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    ulong doff[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };

    int row = get_global_id(0);
    if (row >= ne01*ne02) {
        return;
    }

    int i01 = row % ne01;
    int i02 = row / ne01;
    ulong srow = (ulong) i02*nbs2 + (ulong) i01*nbs1;
    ulong drow = (ulong) i02*nbd1 + (ulong) i01*ne00*sizeof(float);

    for (int t = 0; t < k; ++t) {
        global const float * src = (global const float *)((global char *) src0 + soff[t] + srow);
        global float * d = (global float *)((global char *) dst + doff[t] + drow);
        for (int i00 = 0; i00 < ne00; ++i00) {
            d[i00] = src[i00];
        }
    }
}

kernel void kernel_cpy_i32_i32(
        global int * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global int*)((global char*)src0 + offset0);
    dst = (global int*)((global char*)dst + offsetd);

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0);

    const int step = get_local_size(0);

    ulong n = (((ulong) i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const int * src = (global int *)((global char *) src0 + i03*nb03 + i02*nb02 + i01*nb01 + i00*nb00);
        global int * out = (global int *)((global char *) dst + off);
        out[0] = src[0];
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}

// Contiguous f32 copy, one work item per float4 over the whole tensor. The kernels above map
// one workgroup to each row, which leaves a tensor with few long rows on a single compute unit.
// vload4/vstore4 rather than a float4 cast: these buffers carry an arbitrary 4-byte view offset.
kernel void kernel_cpy_f32_f32_flat(
        global float * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        ulong ne,
        ulong n4
) {
    src0 = (global float*)((global char*)src0 + offset0);
    dst  = (global float*)((global char*)dst  + offsetd);

    const ulong i = get_global_id(0);

    if (i < n4) {
        vstore4(vload4(i, src0), i, dst);
    } else if (i == n4) {
        for (ulong t = n4 * 4; t < ne; ++t) {
            dst[t] = src0[t];
        }
    }
}

// f32 copy between tensors of the same shape whose rows are contiguous on both sides but whose
// rows are strided (a view into a larger tensor, e.g. the recurrent-state snapshot planes, which
// sit mem_size rows apart). One work item per float4 of a row, dimension 1 over the rows: the
// row-mapped kernel above runs such a copy (a few rows of ~10^6 floats) on a handful of workgroups.
kernel void kernel_cpy_f32_f32_rows(
        global char * src0,
        ulong offset0,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        ulong nb1,
        ulong nb2,
        ulong nb3
) {
    const ulong i  = get_global_id(0); // float4 within the row
    const int   ir = get_global_id(1); // row, over ne01*ne02*ne03

    const int i01 = ir % ne01;
    const int i02 = (ir / ne01) % ne02;
    const int i03 = ir / (ne01*ne02);

    global const float * s = (global const float *)(src0 + offset0 + i01*nb01 + i02*nb02 + i03*nb03);
    global       float * d = (global       float *)(dst  + offsetd + i01*nb1  + i02*nb2  + i03*nb3);

    const ulong n4 = (ulong) ne00 / 4;

    if (i < n4) {
        vstore4(vload4(i, s), i, d);
    } else if (i == n4) {
        for (ulong t = n4 * 4; t < (ulong) ne00; ++t) {
            d[t] = s[t];
        }
    }
}

kernel void kernel_cpy_i32_f32(
        global int * src0,
        ulong offset0,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global int *) ((global char *) src0 + offset0);
    dst  = (global float *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int step = get_local_size(0);

    ulong n = ((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const int * src = (global const int *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global float * out = (global float *)((global char *) dst + off);
        out[0] = convert_float(src[0]);
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}


kernel void kernel_cpy_f32_i32(
        global float * src0,
        ulong offset0,
        global int * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne03,
        ulong nb00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne0,
        int ne1,
        int ne2,
        int ne3,
        ulong nb0,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2
) {
    src0 = (global float *) ((global char *) src0 + offset0);
    dst  = (global int *) ((global char *) dst  + offsetd);

    const ulong i01 = get_group_id(0);
    const ulong i02 = get_group_id(1);
    const ulong i03 = get_group_id(2);

    const int step = get_local_size(0);

    ulong n = ((i03 * ne02 + i02) * ne01 + i01) * ne00 + get_local_id(0);
    uint i0, i1, i2, i3;
    ulong off;
    cpy_dst_seed(n, ne0, ne1, ne2, m0, s0, m1, s1, m2, s2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);

    for (int i00 = get_local_id(0); i00 < ne00; i00 += step) {
        global const float * src = (global const float *) ((global char *) src0 + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
        global int * out = (global int *)((global char *) dst + off);
        out[0] = convert_int_rtz(src[0]);
        cpy_dst_advance(step, ne0, ne1, ne2, nb0, nb1, nb2, nb3, &i0, &i1, &i2, &i3, &off);
    }
}
