// 0441: an F32 product of K = 16 (ggml-opencl-f32-k16.h; Inkling 2's relative-position table). A program of its own,
// Intel only: a device whose compiler refuses it keeps the tiled GEMM (kernels/mul_mm_f32_f32_l4_lm.cl).
//
// A lane a row, 16 lanes a subgroup: row r's 16 values in registers, then 8 columns a work-item. A column's 16 values
// are one row of a subgroup block read (lane k holds b[c][k], 8 full columns a read), and B(k) gives every lane value
// k. An output is s = mad(a_k, b_k, s) for k = 0..15 from s = 0: kernel_mul_mm_f32_f32_l4_lm's operation and order at
// K = 16. src0 [16, ne01] and src1 [16, ne11] contiguous at 16-byte offsets; dst column c at c * stride_d.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_f32_f32_k16(
    global const char * src0,
    ulong offset0,
    global const char * src1,
    ulong offset1,
    global char * dst,
    ulong offsetd,
    int ne01,
    int ne11,
    int stride_d
) {
    const int r = get_global_id(0);
    // a lane past the last row reads that row and stores nothing: every lane of a subgroup takes the block reads
    global const float4 * a = (global const float4 *)(src0 + offset0) + (ulong) min(r, ne01 - 1) * 4;
    const float4 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const int c0 = get_group_id(1) * 8;   // a work-group is one column group: the same for every lane of a subgroup
    const int n  = min(8, ne11 - c0);
    global const uint * b = (global const uint *)(src1 + offset1) + (ulong) c0 * 16;
    global float * d = (global float *)(dst + offsetd) + (ulong) c0 * stride_d + r;
    float bv[8];
    if (n == 8) {
        vstore8(as_float8(intel_sub_group_block_read8(b)), 0, bv);
    } else {
        for (int i = 0; i < n; ++i) {
            bv[i] = as_float(intel_sub_group_block_read(b + i * 16));
        }
    }
    for (int i = 0; i < n; ++i) {
        const float bc = bv[i];
#define B(k) sub_group_broadcast(bc, k)
        float s = 0.0f;
        s = mad(a0.s0, B( 0), s); s = mad(a0.s1, B( 1), s); s = mad(a0.s2, B( 2), s); s = mad(a0.s3, B( 3), s);
        s = mad(a1.s0, B( 4), s); s = mad(a1.s1, B( 5), s); s = mad(a1.s2, B( 6), s); s = mad(a1.s3, B( 7), s);
        s = mad(a2.s0, B( 8), s); s = mad(a2.s1, B( 9), s); s = mad(a2.s2, B(10), s); s = mad(a2.s3, B(11), s);
        s = mad(a3.s0, B(12), s); s = mad(a3.s1, B(13), s); s = mad(a3.s2, B(14), s); s = mad(a3.s3, B(15), s);
#undef B
        if (r < ne01) {
            *d = s;
        }
        d += stride_d;
    }
}
