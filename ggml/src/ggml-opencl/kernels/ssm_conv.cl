// 0262: -DSSM_CONV_ADD=1 builds the conv + residual add form of the two kernels below under their own names:
// the same-shape f32 residual is added at the store. The plain build's text is unchanged.
// 0283: -DSSM_CONV_ADD=1 -DSSM_CONV_TAIL=1 builds the conv tail form under its own names: the residual add, then
// the SCALE's x * scale + bias and, when add2 is 1, the add of a same-shape f32 stream, in one store. Item C's
// build and the plain build are unchanged.
#ifdef SSM_CONV_TAIL
#define kernel_ssm_conv_f32_f32   kernel_ssm_conv_tail_f32_f32
#define kernel_ssm_conv_f32_f32_4 kernel_ssm_conv_tail_f32_f32_4
#elif defined(SSM_CONV_ADD)
#define kernel_ssm_conv_f32_f32   kernel_ssm_conv_add_f32_f32
#define kernel_ssm_conv_f32_f32_4 kernel_ssm_conv_add_f32_f32_4
#endif
#if defined(SSM_CONV_TAIL) && defined(SSM_CONV_TAIL_BREAK)
#error the tail program is broken on purpose (a test option)
#endif

kernel void kernel_ssm_conv_f32_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2,
    int           act,    // 1: a following SILU folded in (kernel_silu's formula; patch 0049)
    int           ne01    // 0072: the dim-0 count, the rounded tail exits at it
#ifdef SSM_CONV_ADD
    , global char * res,  // 0262: the same-shape f32 residual, added at the store (not read in the plain build)
    ulong         offsetr,
    uint          opaque  // 0 from the host: the compiler cannot regroup the tap sum with the residual through it
#ifdef SSM_CONV_TAIL
    , global char * st,   // 0283: the second ADD's stream (the residual's buffer, unread, when add2 is 0)
    ulong         offsets,
    float         scale,  // the SCALE's op_params words 0 and 1, run-time arguments (a literal 0 bias allows a mul)
    float         bias,
    int           add2    // 1: the five-node form, the stream added after the scale; 0: the four-node form
#endif
#endif
){
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    if (ir >= ne01) {   // 0072: exit the rounded uniform launch's tail
        return;
    }

    int nc  = ne10;

    global float * s = (global float *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float * c = (global float *) (src1 + ir*nb11);
    global float * d = (global float *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

#ifdef SSM_CONV_ADD
    // the residual is read before the store because dst may be the residual's own buffer (the in-place
    // case; each work item reads and writes only its own element)
    const float r = *(global float *) (res + offsetr + ir*nb0 + i2*nb1 + i3*nb2);
#endif
#ifdef SSM_CONV_TAIL
    // 0283: the stream is read before the store too: dst may be the stream's own buffer (the in-place case)
    const float sv = add2 ? *(global float *) (st + offsets + ir*nb0 + i2*nb1 + i3*nb2) : 0.0f;
#endif

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

#if defined(SSM_CONV_TAIL)
#if defined(SSM_CONV_ADD_RED) && SSM_CONV_ADD_RED == 3
    const float t = as_float(as_uint(sumf) ^ opaque ^ 1u) + r;      // the red case of stage 1: the sum's last bit flipped
#else
    const float t = as_float(as_uint(sumf) ^ opaque) + r;           // stage 1: C's store, ONE f32 add of the residual
#endif
    const float u = as_float(as_uint(t) ^ opaque) * scale + bias;   // stage 2: the scale kernel's expression, ONE mad
    float y = u;
    if (add2) {
        y = as_float(as_uint(u) ^ opaque) + sv;                     // stage 3: the add kernel's ONE f32 add of the stream
    }
#if defined(SSM_CONV_TAIL_RED) && SSM_CONV_TAIL_RED == 1
    if (!add2) { y = as_float(as_uint(y) ^ 1u); }                   // the red case of the four-node store
#elif defined(SSM_CONV_TAIL_RED) && SSM_CONV_TAIL_RED == 2
    if (add2) { y = as_float(as_uint(y) ^ 1u); }                    // the red case of the five-node store
#endif
    d[0] = y;
#elif defined(SSM_CONV_ADD)
#if defined(SSM_CONV_ADD_RED) && SSM_CONV_ADD_RED == 3
    d[0] = as_float(as_uint(sumf) ^ opaque ^ 1u) + r;   // the red case: the stored sum's last bit flipped
#else
    d[0] = as_float(as_uint(sumf) ^ opaque) + r;   // the conv's f32 sum, then ONE f32 add of the residual
#endif
#else
    d[0] = act ? sumf / (1.0f + exp(-sumf)) : sumf;
#endif
}

kernel void kernel_ssm_conv_f32_f32_4(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2,
    int           act,    // 1: a following SILU folded in (kernel_silu's formula; patch 0049)
    int           ne01    // 0072: the dim-0 count, the rounded tail exits at it
#ifdef SSM_CONV_ADD
    , global char * res,  // 0262: the same-shape f32 residual, added at the store (not read in the plain build)
    ulong         offsetr,
    uint          opaque  // 0 from the host: the compiler cannot regroup the tap sum with the residual through it
#ifdef SSM_CONV_TAIL
    , global char * st,   // 0283: the second ADD's stream (the residual's buffer, unread, when add2 is 0)
    ulong         offsets,
    float         scale,  // the SCALE's op_params words 0 and 1, run-time arguments (a literal 0 bias allows a mul)
    float         bias,
    int           add2    // 1: the five-node form, the stream added after the scale; 0: the four-node form
#endif
#endif
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    if (ir >= ne01) {   // 0072: exit the rounded uniform launch's tail
        return;
    }

    int nc = ne10;

    global float4 * s = (global float4 *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float4 * c = (global float4 *) (src1 + ir*nb11);
    global float  * d = (global float  *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

#ifdef SSM_CONV_ADD
    // the residual is read before the store because dst may be the residual's own buffer (the in-place
    // case; each work item reads and writes only its own element)
    const float r = *(global float *) (res + offsetr + ir*nb0 + i2*nb1 + i3*nb2);
#endif
#ifdef SSM_CONV_TAIL
    // 0283: the stream is read before the store too: dst may be the stream's own buffer (the in-place case)
    const float sv = add2 ? *(global float *) (st + offsets + ir*nb0 + i2*nb1 + i3*nb2) : 0.0f;
#endif

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

#if defined(SSM_CONV_TAIL)
#if defined(SSM_CONV_ADD_RED) && SSM_CONV_ADD_RED == 3
    const float t = as_float(as_uint(sumf) ^ opaque ^ 1u) + r;      // the red case of stage 1: the sum's last bit flipped
#else
    const float t = as_float(as_uint(sumf) ^ opaque) + r;           // stage 1: C's store, ONE f32 add of the residual
#endif
    const float u = as_float(as_uint(t) ^ opaque) * scale + bias;   // stage 2: the scale kernel's expression, ONE mad
    float y = u;
    if (add2) {
        y = as_float(as_uint(u) ^ opaque) + sv;                     // stage 3: the add kernel's ONE f32 add of the stream
    }
#if defined(SSM_CONV_TAIL_RED) && SSM_CONV_TAIL_RED == 1
    if (!add2) { y = as_float(as_uint(y) ^ 1u); }                   // the red case of the four-node store
#elif defined(SSM_CONV_TAIL_RED) && SSM_CONV_TAIL_RED == 2
    if (add2) { y = as_float(as_uint(y) ^ 1u); }                    // the red case of the five-node store
#endif
    d[0] = y;
#elif defined(SSM_CONV_ADD)
#if defined(SSM_CONV_ADD_RED) && SSM_CONV_ADD_RED == 3
    d[0] = as_float(as_uint(sumf) ^ opaque ^ 1u) + r;   // the red case: the stored sum's last bit flipped
#else
    d[0] = as_float(as_uint(sumf) ^ opaque) + r;   // the conv's f32 sum, then ONE f32 add of the residual
#endif
#else
    d[0] = act ? sumf / (1.0f + exp(-sumf)) : sumf;
#endif
}
