
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#define QK5_0                   32

// one row's pass: the four qs words, the qh word and the scale
typedef struct {
    ushort4 qs;
    uint    qh;
    half    d;
} block_q5_0_pass;

// the base is a multiple of 16 bytes and il is 0 or 8, so the four qs words are one aligned
// 64-bit load
inline void block_q5_0_load_pass(
    global const uchar * x,
    global const uint  * qh_ptr,
    global const half  * dh,
    int il,
    block_q5_0_pass * p
) {
    p->qs = *((global const ushort4 *)(x + il));
    p->qh = *qh_ptr;
    p->d  = *dh;
}

inline float block_q5_0_dot_y_flat(
    block_q5_0_pass c,
    float sumy,
    float16 yl,
    int il,
    global const float * yb
) {
    float d = (float)c.d;

    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);

    acc.s0 += yl.s0 * (c.qs.s0 & 0x000F);
    acc.s0 += yl.s1 * (c.qs.s0 & 0x0F00);
    acc.s0 += yl.s8 * (c.qs.s0 & 0x00F0);
    acc.s3 += yl.s9 * (c.qs.s0 & 0xF000);

    acc.s0 += yl.s2 * (c.qs.s1 & 0x000F);
    acc.s1 += yl.s3 * (c.qs.s1 & 0x0F00);
    acc.s2 += yl.sa * (c.qs.s1 & 0x00F0);
    acc.s3 += yl.sb * (c.qs.s1 & 0xF000);

    acc.s0 += yl.s4 * (c.qs.s2 & 0x000F);
    acc.s1 += yl.s5 * (c.qs.s2 & 0x0F00);
    acc.s2 += yl.sc * (c.qs.s2 & 0x00F0);
    acc.s3 += yl.sd * (c.qs.s2 & 0xF000);

    acc.s0 += yl.s6 * (c.qs.s3 & 0x000F);
    acc.s1 += yl.s7 * (c.qs.s3 & 0x0F00);
    acc.s2 += yl.se * (c.qs.s3 & 0x00F0);
    acc.s3 += yl.sf * (c.qs.s3 & 0xF000);

    uint qh_val = c.qh;
    uchar qh_lo = (uchar)((qh_val >> il) & 0xFF);
    uchar qh_hi = (uchar)((qh_val >> (il + 16)) & 0xFF);

    float qh_sum = 0.0f;
    qh_sum += yb[0]  * (float)((qh_lo >> 0) & 1);
    qh_sum += yb[1]  * (float)((qh_lo >> 1) & 1);
    qh_sum += yb[2]  * (float)((qh_lo >> 2) & 1);
    qh_sum += yb[3]  * (float)((qh_lo >> 3) & 1);
    qh_sum += yb[4]  * (float)((qh_lo >> 4) & 1);
    qh_sum += yb[5]  * (float)((qh_lo >> 5) & 1);
    qh_sum += yb[6]  * (float)((qh_lo >> 6) & 1);
    qh_sum += yb[7]  * (float)((qh_lo >> 7) & 1);
    qh_sum += yb[16] * (float)((qh_hi >> 0) & 1);
    qh_sum += yb[17] * (float)((qh_hi >> 1) & 1);
    qh_sum += yb[18] * (float)((qh_hi >> 2) & 1);
    qh_sum += yb[19] * (float)((qh_hi >> 3) & 1);
    qh_sum += yb[20] * (float)((qh_hi >> 4) & 1);
    qh_sum += yb[21] * (float)((qh_hi >> 5) & 1);
    qh_sum += yb[22] * (float)((qh_hi >> 6) & 1);
    qh_sum += yb[23] * (float)((qh_hi >> 7) & 1);

    return d * (acc.s0 + acc.s1 + acc.s2 + acc.s3 + 16.0f * qh_sum - 16.0f * sumy);
}

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#define N_DST 4 // each subgroup works on 4 rows
#define N_SIMDGROUP 1 // number of subgroups in a thread group
#define N_SIMDWIDTH 16 // assuming subgroup size is 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 64
#endif

// the 16 y values one block hands a lane pair, and their low-16 sum for the qh term
inline void load_y16(global const float * yb, float * sumy, float16 * yl) {
    float s = 0.0f;

    s += yb[0];
    s += yb[1];
    s += yb[2];
    s += yb[3];
    s += yb[4];
    s += yb[5];
    s += yb[6];
    s += yb[7];

    s += yb[16];
    s += yb[17];
    s += yb[18];
    s += yb[19];
    s += yb[20];
    s += yb[21];
    s += yb[22];
    s += yb[23];

    yl->s0 = yb[0];
    yl->s1 = yb[1]/256.f;

    yl->s2 = yb[2];
    yl->s3 = yb[3]/256.f;

    yl->s4 = yb[4];
    yl->s5 = yb[5]/256.f;

    yl->s6 = yb[6];
    yl->s7 = yb[7]/256.f;

    yl->s8 = yb[16]/16.f;
    yl->s9 = yb[17]/4096.f;

    yl->sa = yb[18]/16.f;
    yl->sb = yb[19]/4096.f;

    yl->sc = yb[20]/16.f;
    yl->sd = yb[21]/4096.f;

    yl->se = yb[22]/16.f;
    yl->sf = yb[23]/4096.f;

    *sumy = s;
}

// the subgroup's lane 0 writes the n_rows values of one work-group's rows into dst at dbase, with
// the per-row bias at bbase when the dispatch carries one; the guard covers a row count that is
// not a whole multiple
inline void emit_rows(global float * dst, global const float * bias, int has_bias,
                      int dbase, int bbase, int first_row, int n_rows, int n_row_limit, const float * tot) {
    if (get_sub_group_local_id() != 0) {
        return;
    }
    for (int k = 0; k < n_rows; ++k) {
        if (first_row + k < n_row_limit) {
            dst[dbase + first_row + k] = has_bias ? tot[k] + bias[bbase + first_row + k] : tot[k];
        }
    }
}

// one row band of a q5_0 matvec into dst, the destination rows at row_off past the output's
// first row: the merged q/k/v matvec hands a band's own planes, its own ne01 and its place in
// one destination (row_off), so all three bands share this body and one launch.
inline void mul_vec_q_n_f32_flat(
        global void * src0_qs,
        global void * src0_qh,
        global void * src0_d,
        global float * src1,
        global const float * bias,
        int has_bias,
        int bias_off,
        global float * dst,
        int row_off,
        int ne00,
        int ne01,
        int ne02,
        int ne10,
        int ne12,
        int ne0,
        int ne1,
        int r2,
        int r3,
        int r1,
        int im,
        int first_row
) {
    const ulong nb = ne00/QK5_0;

    int i12 = im%ne12;
    int i13 = im/ne12;

    ulong offset0 = first_row * nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02);

    ulong offset0_qs = offset0 * (QK5_0/2);

    global uchar * x  = (global uchar *) src0_qs + offset0_qs;
    global uint  * qh = (global uint  *) src0_qh + offset0;
    global half  * d  = (global half  *) src0_d  + offset0;
    global float * y  = (global float *) src1    + r1*ne10 + im*ne00*ne1;

    float16 yl;
    float4 sumf = (float4)(0.f, 0.f, 0.f, 0.f);

    int ix = get_sub_group_local_id()/2;
    int il = 8*(get_sub_group_local_id()%2);

    global float * yb = y + ix * QK5_0 + il;

    block_q5_0_pass p0, p1, p2, p3;

    // this work item's first pass; a work item past the last pass reads nothing
    if (ix < nb) {
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 0*nb*(QK5_0/2), qh + ix + 0*nb, d + ix + 0*nb, il, &p0);
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 1*nb*(QK5_0/2), qh + ix + 1*nb, d + ix + 1*nb, il, &p1);
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 2*nb*(QK5_0/2), qh + ix + 2*nb, d + ix + 2*nb, il, &p2);
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 3*nb*(QK5_0/2), qh + ix + 3*nb, d + ix + 3*nb, il, &p3);
    }

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        // the next pass's planes go out first, so their loads overlap this pass's arithmetic
        int ib_next = ib + N_SIMDWIDTH/2;
        ib_next = ib_next < nb ? ib_next : nb - 1;

        block_q5_0_pass n0, n1, n2, n3;
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 0*nb*(QK5_0/2), qh + ib_next + 0*nb, d + ib_next + 0*nb, il, &n0);
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 1*nb*(QK5_0/2), qh + ib_next + 1*nb, d + ib_next + 1*nb, il, &n1);
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 2*nb*(QK5_0/2), qh + ib_next + 2*nb, d + ib_next + 2*nb, il, &n2);
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 3*nb*(QK5_0/2), qh + ib_next + 3*nb, d + ib_next + 3*nb, il, &n3);

        float sumy = 0.0f;
        load_y16(yb, &sumy, &yl);

        sumf.s0 += block_q5_0_dot_y_flat(p0, sumy, yl, il, yb);
        sumf.s1 += block_q5_0_dot_y_flat(p1, sumy, yl, il, yb);
        sumf.s2 += block_q5_0_dot_y_flat(p2, sumy, yl, il, yb);
        sumf.s3 += block_q5_0_dot_y_flat(p3, sumy, yl, il, yb);

        p0 = n0;
        p1 = n1;
        p2 = n2;
        p3 = n3;

        yb += QK5_0 * (N_SIMDWIDTH/2);
    }

    float tot[4] = {
        sub_group_reduce_add(sumf.s0), sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2), sub_group_reduce_add(sumf.s3)
    };

    emit_rows(dst, bias, has_bias, r1*ne0 + im*ne0*ne1 + row_off, bias_off, first_row, 4, ne01, tot);
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q5_0_f32_flat(
        global void * src0_qs,
        global void * src0_qh,
        global void * src0_d,
        global float * src1,
        ulong offset1,
        global const float * bias,
        ulong offsetb,
        int has_bias,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne10,
        int ne12,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src1 = (global float*)((global char*)src1 + offset1);
    bias = (global const float*)((global char*)bias + offsetb);
    dst = (global float*)((global char*)dst + offsetd);

    const int r0 = get_group_id(0);
    const int r1 = get_group_id(1);
    const int im = get_group_id(2);
    const int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;
    // the bias element of a row: the same index the store uses, without row_off, which is 0 here
    const int bias_off = r1*ne0 + im*ne0*ne1;

    mul_vec_q_n_f32_flat(src0_qs, src0_qh, src0_d, src1, bias, has_bias, bias_off, dst, 0,
                         ne00, ne01, ne02, ne10, ne12, ne0, ne1, r2, r3, r1, im, first_row);
}

// two rows a work-group: twice the work-groups of the body above at half the rows each, for a row
// grid that leaves a wave unfilled. The rows are independent, a row's work items and their order
// are the block walk of its own nb and the lane, so the result is the same value the 4-row body
// writes for that row.
inline void mul_vec_q_n_f32_flat2(
        global void * src0_qs,
        global void * src0_qh,
        global void * src0_d,
        global float * src1,
        global const float * bias,
        int has_bias,
        int bias_off,
        global float * dst,
        int row_off,
        int ne00,
        int ne01,
        int ne02,
        int ne10,
        int ne12,
        int ne0,
        int ne1,
        int r2,
        int r3,
        int r1,
        int im,
        int first_row
) {
    const ulong nb = ne00/QK5_0;

    int i12 = im%ne12;
    int i13 = im/ne12;

    ulong offset0 = first_row * nb + (i12/r2)*(nb*ne01) + (i13/r3)*(nb*ne01*ne02);

    ulong offset0_qs = offset0 * (QK5_0/2);

    global uchar * x  = (global uchar *) src0_qs + offset0_qs;
    global uint  * qh = (global uint  *) src0_qh + offset0;
    global half  * d  = (global half  *) src0_d  + offset0;
    global float * y  = (global float *) src1    + r1*ne10 + im*ne00*ne1;

    float16 yl;
    float2 sumf = (float2)(0.f, 0.f);

    int ix = get_sub_group_local_id()/2;
    int il = 8*(get_sub_group_local_id()%2);

    global float * yb = y + ix * QK5_0 + il;

    block_q5_0_pass p0, p1;

    // this work item's first pass; a work item past the last pass reads nothing
    if (ix < nb) {
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 0*nb*(QK5_0/2), qh + ix + 0*nb, d + ix + 0*nb, il, &p0);
        block_q5_0_load_pass(x + ix*(QK5_0/2) + 1*nb*(QK5_0/2), qh + ix + 1*nb, d + ix + 1*nb, il, &p1);
    }

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        // the next pass's planes go out first, so their loads overlap this pass's arithmetic
        int ib_next = ib + N_SIMDWIDTH/2;
        ib_next = ib_next < nb ? ib_next : nb - 1;

        block_q5_0_pass n0, n1;
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 0*nb*(QK5_0/2), qh + ib_next + 0*nb, d + ib_next + 0*nb, il, &n0);
        block_q5_0_load_pass(x + ib_next*(QK5_0/2) + 1*nb*(QK5_0/2), qh + ib_next + 1*nb, d + ib_next + 1*nb, il, &n1);

        float sumy = 0.0f;
        load_y16(yb, &sumy, &yl);

        sumf.s0 += block_q5_0_dot_y_flat(p0, sumy, yl, il, yb);
        sumf.s1 += block_q5_0_dot_y_flat(p1, sumy, yl, il, yb);

        p0 = n0;
        p1 = n1;

        yb += QK5_0 * (N_SIMDWIDTH/2);
    }

    float tot[2] = {
        sub_group_reduce_add(sumf.s0), sub_group_reduce_add(sumf.s1)
    };

    emit_rows(dst, bias, has_bias, r1*ne0 + im*ne0*ne1 + row_off, bias_off, first_row, 2, ne01, tot);
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q5_0_f32_flat2(
        global void * src0_qs,
        global void * src0_qh,
        global void * src0_d,
        global float * src1,
        ulong offset1,
        global const float * bias,
        ulong offsetb,
        int has_bias,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne02,
        int ne10,
        int ne12,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src1 = (global float*)((global char*)src1 + offset1);
    bias = (global const float*)((global char*)bias + offsetb);
    dst = (global float*)((global char*)dst + offsetd);

    const int r0 = get_group_id(0);
    const int r1 = get_group_id(1);
    const int im = get_group_id(2);
    const int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * 2;
    // the bias element of a row: the same index the store uses, without row_off, which is 0 here
    const int bias_off = r1*ne0 + im*ne0*ne1;

    mul_vec_q_n_f32_flat2(src0_qs, src0_qh, src0_d, src1, bias, has_bias, bias_off, dst, 0,
                          ne00, ne01, ne02, ne10, ne12, ne0, ne1, r2, r3, r1, im, first_row);
}

// the q/k/v bands of one layer into ONE destination (ne0 = RQ+RK+RV, the merged row stride), one
// launch of the three bands' work-groups: group r0 picks its band by two comparisons, then works
// the band's own planes and its own ne01 guard, its rows starting row_off past dst's first row.
// The three band row counts must be multiples of a group (N_SIMDGROUP*N_DST), so no group spans
// two bands.
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q5_0_f32_flat_qkv(
        global void * src0_qs0,
        global void * src0_qh0,
        global void * src0_d0,
        global void * src0_qs1,
        global void * src0_qh1,
        global void * src0_d1,
        global void * src0_qs2,
        global void * src0_qh2,
        global void * src0_d2,
        global float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01_0,
        int ne01_1,
        int ne01_2,
        int ne10,
        int ne0,
        int ne1,
        global const float * bias0,
        ulong bias_off0,
        int has_bias0,
        global const float * bias1,
        ulong bias_off1,
        int has_bias1,
        global const float * bias2,
        ulong bias_off2,
        int has_bias2
) {
    src1 = (global float*)((global char*)src1 + offset1);
    dst  = (global float*)((global char*)dst + offsetd);

    const int r0 = get_group_id(0);
    const int r1 = get_group_id(1);

    const int g0 = ne01_0 / N_DST;
    const int g1 = g0 + ne01_1 / N_DST;
    const int gband = r0 < g0 ? 0 : (r0 < g1 ? 1 : 2);
    const int gstart = gband == 0 ? 0 : (gband == 1 ? g0 : g1);

    global void * src0_qs = gband == 0 ? src0_qs0 : (gband == 1 ? src0_qs1 : src0_qs2);
    global void * src0_qh = gband == 0 ? src0_qh0 : (gband == 1 ? src0_qh1 : src0_qh2);
    global void * src0_d  = gband == 0 ? src0_d0  : (gband == 1 ? src0_d1  : src0_d2);
    const int ne01 = gband == 0 ? ne01_0 : (gband == 1 ? ne01_1 : ne01_2);
    const int row_off = gstart * N_DST;

    // the band's own bias buffer: one row per band row, the same for every token, so the
    // shared body indexes it from its own row 0 (bias_off 0)
    global const float * bias = gband == 0 ? bias0 : (gband == 1 ? bias1 : bias2);
    const ulong bias_off = gband == 0 ? bias_off0 : (gband == 1 ? bias_off1 : bias_off2);
    const int has_bias = gband == 0 ? has_bias0 : (gband == 1 ? has_bias1 : has_bias2);
    bias = (global const float *)((global const char *) bias + bias_off);

    const int first_row = (r0 - gstart) * N_SIMDGROUP * N_DST + get_sub_group_id() * N_DST;

    mul_vec_q_n_f32_flat(src0_qs, src0_qh, src0_d, src1, bias, has_bias, 0, dst, row_off,
                         ne00, ne01, 1, ne10, 1, ne0, ne1, 1, 1, r1, 0, first_row);
}
