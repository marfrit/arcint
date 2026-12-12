#define KERNEL_REPEAT(SUFFIX, T)                                                  \
kernel void kernel_repeat_##SUFFIX(                                               \
        global const char * src0,                                                 \
        ulong               offset0,                                              \
        global       char * dst,                                                  \
        ulong               offsetd,                                              \
        int     ne00,                                                             \
        int     ne01,                                                             \
        int     ne02,                                                             \
        int     ne03,                                                             \
        ulong   nb00,                                                             \
        ulong   nb01,                                                             \
        ulong   nb02,                                                             \
        ulong   nb03,                                                             \
        int     ne0,                                                              \
        ulong   nb0,                                                              \
        ulong   nb1,                                                              \
        ulong   nb2,                                                              \
        ulong   nb3                                                               \
) {                                                                               \
    src0 = src0 + offset0;                                                        \
    dst  = dst  + offsetd;                                                        \
                                                                                  \
    const int i3 = get_group_id(2);                                               \
    const int i2 = get_group_id(1);                                               \
    const int i1 = get_group_id(0);                                               \
                                                                                  \
    const int i03 = i3%ne03;                                                      \
    const int i02 = i2%ne02;                                                      \
    const int i01 = i1%ne01;                                                      \
                                                                                  \
    global const char * src0_ptr = src0 + i03*nb03 + i02*nb02 + i01*nb01;         \
    global       char * dst_ptr  = dst  +  i3*nb3  +  i2*nb2  +  i1*nb1;          \
                                                                                  \
    for (int i0 = get_local_id(0); i0 < ne0; i0 += get_local_size(0)) {           \
        const int i00 = i0%ne00;                                                  \
        *((global T *)(dst_ptr + i0*nb0)) = *((global T *)(src0_ptr + i00*nb00)); \
    }                                                                             \
}


// small shapes: one work item copies one element of the whole output.
// The generic kernel above walks ne0 with a strided step in one work item, which is
// latency bound for a few kilobytes.
kernel void kernel_repeat_f32_small(
        global const char * src0,
        ulong               offset0,
        global       char * dst,
        ulong               offsetd,
        int     ne00,
        int     ne01,
        int     ne02,
        int     ne03,
        ulong   nb00,
        ulong   nb01,
        ulong   nb02,
        ulong   nb03,
        int     ne0,
        ulong   nb0,
        ulong   nb1,
        ulong   nb2,
        ulong   nb3,
        int     ne1
) {
    src0 = src0 + offset0;
    dst  = dst  + offsetd;

    int g = get_global_id(0);
    if (g >= ne0*ne1) {
        return;
    }

    const int i0 = g % ne0;
    const int i1 = g / ne0;
    const int i2 = get_global_id(1);
    const int i3 = get_global_id(2);

    global const char * src0_ptr = src0 + (i3%ne03)*nb03 + (i2%ne02)*nb02 + (i1%ne01)*nb01;
    global       char * dst_ptr  = dst  +  i3*nb3  +  i2*nb2  +  i1*nb1;

    *((global float *)(dst_ptr + i0*nb0)) = *((global const float *)(src0_ptr + (i0%ne00)*nb00));
}

KERNEL_REPEAT(f32, float)
KERNEL_REPEAT(f16, ushort)
KERNEL_REPEAT(i32, int)
