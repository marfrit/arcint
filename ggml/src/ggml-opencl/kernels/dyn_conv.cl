// 0294: Inkling 2 Mini's dynamic-tap convolution (GGML_OP_DYN_CONV) as one launch, n_conv 4, its own program.
// A work item is a channel ir (gid 0), a token i2 of its sequence (gid 1) and a sequence i3 (gid 2), the map of
// ssm_conv.cl's kernel_ssm_conv_f32_f32_4, whose conv loop it keeps as it is. The chain it replaces rounds to f32
// after every node: the conv's sum; for the lags 0, 1, 2, 3 in that order one product (the input at t - lag times
// the head's tap of that lag) and one add; the add of the token's own input (x's newest column, the chain's
// residual); the scale's one mad with its bias. Each value entering an add or the mad first passes an XOR with
// `opaque`, an argument the host sets to 0, so the program's relaxed-math options can neither contract a product
// into an add nor regroup the sums: each operation stays the chain kernel's own single f32 operation.
// Test options (GGML_OPENCL_DYN_CONV_OPTS): -DDYN_CONV_RED=1 flips the stored value's last bit, =2 sums the lags
// 3, 2, 1, 0, =3 reads the taps of the head (h + 1) mod H; -DDYN_CONV_BREAK=1 makes the program fail to build.
#if defined(DYN_CONV_BREAK)
#error the dyn conv program is broken on purpose (a test option)
#endif

kernel void kernel_dyn_conv_f32_4(
    global char * src0,     // x [n_conv-1+T, C, S], contiguous
    ulong         offset0,
    global char * src1,     // the conv weight [n_conv, C]
    ulong         offset1,
    global char * src2,     // the taps [n_conv*H, T*S], rows contiguous
    ulong         offset2,
    global char * dst,      // [C, T*S]
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,     // n_conv
    ulong         nb11,
    ulong         nb21,     // the taps' row step
    ulong         nb1,      // dst's row step
    int           ne01,     // C: the rounded launch's tail exits at it
    int           n_t,      // the tokens a sequence
    uint          cph,      // the channels a head, C/H
    uint          hmul,     // floor((2^32 - 1)/cph), from the host: the head index without a division
    uint          n_h,      // H
    float         scale,    // the chain's SCALE, run-time arguments (a literal 0 bias allows a mul)
    float         bias,
    uint          opaque    // 0 from the host
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    if (ir >= ne01) {
        return;
    }

    int nc = ne10;

    global float4 * s = (global float4 *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float4 * c = (global float4 *) (src1 + ir*nb11);
    global float  * d = (global float  *) (dst  + ir*sizeof(float) + (i2 + i3*n_t)*nb1);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    // the head ir/cph: mul_hi undershoots by at most one, the compare adds it back (integer only; the device
    // emulates an integer division with float operations, which would mix into the store's sequence)
    uint h = mul_hi((uint) ir, hmul);
    h += (h + 1)*cph <= (uint) ir ? 1u : 0u;
#if defined(DYN_CONV_RED) && DYN_CONV_RED == 3
    h = h + 1 == n_h ? 0u : h + 1;
#endif
    const float4 tp = *(global float4 *) (src2 + h*4*sizeof(float) + (i2 + i3*n_t)*nb21);   // the head's taps, lag 0 .. 3
    const float4 xs = s[0];   // x[t .. t+3]: lag l multiplies x[t+3-l], xs.w is the token's own input

    float o = sumf;
#if defined(DYN_CONV_RED) && DYN_CONV_RED == 2
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(tp.s3 * xs.x) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(tp.s2 * xs.y) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(tp.s1 * xs.z) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(tp.s0 * xs.w) ^ opaque);
#else
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.w * tp.s0) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.z * tp.s1) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.y * tp.s2) ^ opaque);
    o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.x * tp.s3) ^ opaque);
#endif
    const float r = xs.w + as_float(as_uint(o) ^ opaque);
    d[0] = as_float(as_uint(r) ^ opaque) * scale + bias;
#if defined(DYN_CONV_RED) && DYN_CONV_RED == 1
    d[0] = as_float(as_uint(d[0]) ^ 1u);
#endif
}
