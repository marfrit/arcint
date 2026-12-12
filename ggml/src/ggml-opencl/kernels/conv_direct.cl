// 0296: Inkling 2 Mini's short convolutions in the direct layout (GGML_OP_DYN_CONV, layout word 1), n_conv 4, its own
// program. A work item is a channel ir (gid 0), a token i2 of its sequence (gid 1) and a sequence i3 (gid 2), the map
// of ssm_conv.cl's kernel_ssm_conv_f32_f32_4. The op reads the conv's four inputs where they lie: the history's view
// for the columns before the token's sequence starts, else cur's tokens (the bits the CONCAT of the chain copies), so
// no CONCAT of cur is read. The chain it replaces rounds to f32 after every node: the conv's sum (the plain conv
// kernel's dot, added to a zero); at a site with taps, for the lags 0, 1, 2, 3 in that order one product (the input at
// t - lag times the head's tap of that lag) and one add (item C3's lines); the add of the token's own input (cur
// itself, the conv input's newest column, already in a register); the scale's one mad with its bias; at a post site
// the layer's add of the stream. Each value entering an add or the mad first passes an XOR with `opaque`, an argument
// the host sets to 0, so the program's relaxed-math options can neither contract a product into an add nor regroup
// the sums; the conv's sum starts from that zero too, so the compiler keeps the plain conv kernel's add of the dot to
// 0 (it turns a -0 dot into +0). Three kernels share one body; their taps and stream flags are constants, so the dead
// branches are not compiled.
// Test options (GGML_OPENCL_CONV_DIRECT_OPTS): -DCONV_DIRECT_RED=1 flips the stored value's last bit, =2 sums the lags
// 3, 2, 1, 0, =3 reads the taps of the head (h + 1) mod H, =4 reads the history's columns at every token (the inputs
// of token 0); -DCONV_DIRECT_BREAK=1 makes the program fail to build.
#if defined(CONV_DIRECT_BREAK)
#error the conv direct program is broken on purpose (a test option)
#endif

// x[t+i] of the item's channel: the history's column t+i while t+i < 3, else cur's token t+i-3
inline float conv_direct_x(global const char * cur, global const char * past, int t, int i, ulong nb01) {
    return t + i >= 3 ? *(global const float *) (cur + (t + i - 3)*nb01) : *(global const float *) (past + (t + i)*sizeof(float));
}

// the three kernels' arguments, the same for each (a kernel without taps or a stream does not read those buffers)
#define CONV_DIRECT_PARAMS \
    global char * src0,     \
    ulong         offset0,  \
    global char * src1,     \
    ulong         offset1,  \
    global char * src2,     \
    ulong         offset2,  \
    global char * src3,     \
    ulong         offset3,  \
    global char * src4,     \
    ulong         offset4,  \
    global char * dst,      \
    ulong         offsetd,  \
    ulong         nb01,     \
    ulong         nb11,     \
    ulong         nb21,     \
    ulong         nb31,     \
    ulong         nb32,     \
    ulong         nb41,     \
    ulong         nb1,      \
    int           ne00,     \
    int           n_t,      \
    uint          cph,      \
    uint          hmul,     \
    uint          n_h,      \
    float         scale,    \
    float         bias,     \
    uint          opaque

#define CONV_DIRECT_PASS \
    src0, offset0, src1, offset1, src2, offset2, src3, offset3, src4, offset4, dst, offsetd, \
    nb01, nb11, nb21, nb31, nb32, nb41, nb1, ne00, n_t, cph, hmul, n_h, scale, bias, opaque

// src0 cur [C, T*S], rows contiguous (nb01 its row step); src1 the conv weight [4, C], contiguous; src2 the taps
// [4*H, T*S], rows contiguous; src3 the history [3, C, S], rows contiguous (nb31, nb32); src4 the stream [C, T*S], rows
// contiguous; dst [C, T*S] (nb1). ne00 is C: the rounded launch's tail exits at it. cph = C/H, hmul =
// floor((2^32 - 1)/cph) from the host: the head index without a division. scale and bias are run-time arguments (a
// literal 0 bias allows a mul).
inline void conv_direct(CONV_DIRECT_PARAMS, const int taps, const int stream) {
    const int ir = get_global_id(0);
    const int i2 = get_global_id(1);
    const int i3 = get_global_id(2);

    if (ir >= ne00) {
        return;
    }

    const int tok = i2 + i3*n_t;

    global const char * cur  = (global const char *) (src0 + offset0) + ir*sizeof(float) + i3*n_t*nb01;
    global const char * past = (global const char *) (src3 + offset3) + ir*nb31 + i3*nb32;
    global float4 * c = (global float4 *) (src1 + offset1 + ir*nb11);
    global float  * d = (global float  *) (dst  + offsetd + ir*sizeof(float) + tok*nb1);

#if defined(CONV_DIRECT_RED) && CONV_DIRECT_RED == 4
    const int tx = 0;
#else
    const int tx = i2;
#endif
    // x[t .. t+3]: lag l multiplies x[t+3-l], xs.w is the token's own input
    const float4 xs = (float4) (conv_direct_x(cur, past, tx, 0, nb01), conv_direct_x(cur, past, tx, 1, nb01),
                                conv_direct_x(cur, past, tx, 2, nb01), conv_direct_x(cur, past, tx, 3, nb01));

    float sumf = as_float(opaque);
    sumf += dot(xs, c[0]);

    float o = sumf;
    if (taps) {
        // the head ir/cph: mul_hi undershoots by at most one, the compare adds it back (integer only)
        uint h = mul_hi((uint) ir, hmul);
        h += (h + 1)*cph <= (uint) ir ? 1u : 0u;
#if defined(CONV_DIRECT_RED) && CONV_DIRECT_RED == 3
        h = h + 1 == n_h ? 0u : h + 1;
#endif
        const float4 tp = *(global const float4 *) (src2 + offset2 + h*4*sizeof(float) + tok*nb21);   // lag 0 .. 3
#if defined(CONV_DIRECT_RED) && CONV_DIRECT_RED == 2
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
    }
    const float r = xs.w + as_float(as_uint(o) ^ opaque);
    float y = as_float(as_uint(r) ^ opaque) * scale + bias;
    if (stream) {
        const float sv = *(global const float *) (src4 + offset4 + ir*sizeof(float) + tok*nb41);
        y = as_float(as_uint(y) ^ opaque) + sv;
    }
    d[0] = y;
#if defined(CONV_DIRECT_RED) && CONV_DIRECT_RED == 1
    d[0] = as_float(as_uint(d[0]) ^ 1u);
#endif
}

// the plain sites: the K and V convolutions of the SWA layers, the block-start attention posts
kernel void kernel_conv_direct_f32_4(CONV_DIRECT_PARAMS) {
    conv_direct(CONV_DIRECT_PASS, 0, 0);
}

// the dynamic-tap sites: the K and V convolutions of the full-attention layers
kernel void kernel_conv_direct_taps_f32_4(CONV_DIRECT_PARAMS) {
    conv_direct(CONV_DIRECT_PASS, 1, 0);
}

// the post sites whose layer adds the residual stream after the conv (attention post, FFN post)
kernel void kernel_conv_direct_stream_f32_4(CONV_DIRECT_PARAMS) {
    conv_direct(CONV_DIRECT_PASS, 0, 1);
}
