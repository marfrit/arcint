// 0362: Inkling 2 Mini's conv state store as one launch (GGML_OP_CONV_STATE_STORE, C5), its own program. One work
// item copies one 32-bit word of a rollback window: gid 0 the channel c, gid 1 the plane k and the column j
// (k*n_cols + j), gid 2 the sequence s. The window's column x = n_t - k + j is the history's column x below n_cols,
// else the token s*n_t + x - n_cols of the source that holds c (the sources' first channels c1 <= c2 <= c3; an absent
// source starts at the channel count). Words only: nothing here computes, so every bit, a NaN's payload and a
// negative zero's sign included, reaches the state as it was read.
// Test options (GGML_OPENCL_CONV_STORE_OPTS): -DCONV_STORE_RED=1 flips the stored word's last bit, =2 writes window k
// into plane kw-1-k (the slots reversed), =3 reads source 3's channels from source 2 (its channel modulo source 2's
// count); -DCONV_STORE_BREAK=1 makes the program fail to build.
#if defined(CONV_STORE_BREAK)
#error the conv store program is broken on purpose (a test option)
#endif

kernel void kernel_conv_state_store_f32(
        global const char * past, ulong off_p, ulong nb_p1, ulong nb_p2,
        global const char * s0, ulong off0, ulong nb01,
        global const char * s1, ulong off1, ulong nb11,
        global const char * s2, ulong off2, ulong nb21,
        global const char * s3, ulong off3, ulong nb31,
        int c1, int c2, int c3,
        global char * dst, ulong offd, ulong nbd1, ulong nbd2, ulong nbd3,
        int n_cols, int n_t, int kw) {
    const int c  = get_global_id(0);
    const int kj = get_global_id(1);
    const int s  = get_global_id(2);
    const int k  = kj / n_cols;
    const int j  = kj - k*n_cols;
    const int x  = n_t - k + j;

    global const uint * from;
    if (x < n_cols) {
        from = (global const uint *) (past + off_p + x*sizeof(uint) + c*nb_p1 + s*nb_p2);
    } else {
        const ulong t = (ulong) s*n_t + (ulong) (x - n_cols);
        if (c >= c3) {
            from = (global const uint *) (s3 + off3 + (c - c3)*sizeof(uint) + t*nb31);
        } else if (c >= c2) {
#if defined(CONV_STORE_RED) && CONV_STORE_RED == 3
            from = (global const uint *) (s1 + off1 + ((c - c2) % (c2 - c1))*sizeof(uint) + t*nb11);
#else
            from = (global const uint *) (s2 + off2 + (c - c2)*sizeof(uint) + t*nb21);
#endif
        } else if (c >= c1) {
            from = (global const uint *) (s1 + off1 + (c - c1)*sizeof(uint) + t*nb11);
        } else {
            from = (global const uint *) (s0 + off0 + c*sizeof(uint) + t*nb01);
        }
    }
    uint v = *from;
#if defined(CONV_STORE_RED) && CONV_STORE_RED == 1
    v ^= 1u;
#endif
#if defined(CONV_STORE_RED) && CONV_STORE_RED == 2
    const int kd = kw - 1 - k;
#else
    const int kd = k;
#endif
    *(global uint *) (dst + offd + j*sizeof(uint) + kd*nbd1 + c*nbd2 + s*nbd3) = v;
}
