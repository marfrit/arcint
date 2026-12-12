// The GPT-OSS routing tops in one kernel: per token, bias add over n_expert, the top k with ggml's own
// order, the k logits gathered, and softmax over them in fp32, writing the ids (i32) and the weights (f32).
// One node of the graph replaces ADD, RESHAPE, ARGSORT, VIEW, GET_ROWS, RESHAPE, SOFT_MAX, RESHAPE, and the
// gather reads what the graph's GET_ROWS reads: the biased logits, the ADD's output.
//
// The order is argsort.cl's, copied: a bitonic network over the padded lanes, initial indices 0..pad-1,
// strict comparisons and no swap on equal values, so a tie falls exactly as the unfused ARGSORT leaves it
// (DESC here; an ASC sort is refused before the launch). The padding lanes carry indices >= n_expert and
// are pushed to the end by the network's own "index >= ne00" conditions, so the first k entries are the
// ids the graph would have taken. A tie test in the device-free cell pins that rule.
//
// The softmax is the unfused one's arithmetic, copied from softmax_4_f32.cl: the k logits are read as
// 4-wide blocks, one block a lane (lane i00 = get_local_id(0), strided by the local size, which is larger
// than the block count here), the max is the componentwise fmax then the same fmax tree, exp is
// exp((x*scale + 0.0f) - max) with scale 1 and no mask, the sums are per lane's s0+s1+s2+s3 and one
// sub-group reduce of them, and the division is the stored exp divided by that sum. The predicates refuse
// a softmax with a mask, a max-bias operand, a scale other than 1 or a bias other than 0, and a k off the
// 4-wide width, so this kernel runs exactly the expression the unfused kernel runs and no lane assignment
// disagrees with it. No f16 path: every operand is f32.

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

#define SWAP(x, y, T) { T tmp = (x); (x) = (y); (y) = tmp; }

enum ggml_sort_order {
    GGML_SORT_ORDER_ASC,
    GGML_SORT_ORDER_DESC,
};

kernel void kernel_moe_route_gptoss(
        global char * probs,       ulong offset_p, ulong nb1_p,
        global char * bias,        ulong offset_b,
        global char * ids,         ulong offset_i, ulong nb1_i,
        global char * w,           ulong offset_w, ulong nb1_w,
        const int     n_expert,
        const int     k,
        const int     n_tokens,
        const int     ne00_pad,
        const int     order,
        const float   scale,
        local float * s_val,
        local int   * s_idx
) {
    const int col = get_local_id(0);   // the expert lane
    const int row = get_group_id(1);   // the token

    if (col >= ne00_pad || row >= n_tokens) {
        return;   // the launch is exact; the rounding tail has no work
    }

    global const float * pp = (global const float *)(probs + offset_p + row*nb1_p);
    global const float * pb = (global const float *)(bias + offset_b);

    // the selection logits: kernel_add's f32 sum, singles this time
    s_val[col] = col < n_expert ? pp[col] + pb[col] : 0.0f;
    s_idx[col] = col;

    barrier(CLK_LOCAL_MEM_FENCE);

    // argsort.cl's network, the values from s_val
    for (int kb = 2; kb <= ne00_pad; kb *= 2) {
        for (int j = kb / 2; j > 0; j /= 2) {
            const int ixj = col ^ j;
            if (ixj > col) {
                if ((col & kb) == 0) {
                    if (s_idx[col] >= n_expert ||
                        (s_idx[ixj] < n_expert && (order == GGML_SORT_ORDER_ASC ?
                            s_val[s_idx[col]] > s_val[s_idx[ixj]] :
                            s_val[s_idx[col]] < s_val[s_idx[ixj]]))
                    ) {
                        SWAP(s_idx[col], s_idx[ixj], int);
                    }
                } else {
                    if (s_idx[ixj] >= n_expert ||
                        (s_idx[col] < n_expert && (order == GGML_SORT_ORDER_ASC ?
                            s_val[s_idx[col]] < s_val[s_idx[ixj]] :
                            s_val[s_idx[col]] > s_val[s_idx[ixj]]))
                    ) {
                        SWAP(s_idx[col], s_idx[ixj], int);
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    global int * pi = (global int *)(ids + offset_i + row*nb1_i);
    if (col < k) {
        pi[col] = s_idx[col];
    }

    // the softmax over the k gathered logits, softmax_4_f32.cl's arithmetic. The gather reads the biased
    // logits (the ADD's output), which is what the graph's GET_ROWS reads: s_val holds probs + bias.
    const int blocks = k / 4;
    float4 lv = (float4)(0.0f);
    if (col < blocks) {
        lv = (float4)(s_val[s_idx[4*col + 0]], s_val[s_idx[4*col + 1]],
                      s_val[s_idx[4*col + 2]], s_val[s_idx[4*col + 3]]);
    }

    // parallel max: one block a lane (the block count is under the local size), no mask, no max bias
    float4 lmax4 = -INFINITY;
    if (col < blocks) {
        lmax4 = fmax(lmax4, lv*scale + 0.0f);
    }
    float lmax = fmax(fmax(lmax4.s0, lmax4.s1), fmax(lmax4.s2, lmax4.s3));
    const float max = sub_group_reduce_max(lmax);

    // parallel sum: exp is kept, stored as the destination and divided by the sum below
    global float * pw = (global float *)(w + offset_w + row*nb1_w);
    float4 lsum4 = 0.0f;
    float4 e4 = (float4)(0.0f);
    if (col < blocks) {
        e4 = exp((lv*scale + 0.0f) - max);
        lsum4 += e4;
        pw[4*col + 0] = e4.s0;
        pw[4*col + 1] = e4.s1;
        pw[4*col + 2] = e4.s2;
        pw[4*col + 3] = e4.s3;
    }
    float lsum = lsum4.s0 + lsum4.s1 + lsum4.s2 + lsum4.s3;
    float sum = sub_group_reduce_add(lsum);

    if (col < blocks) {
        pw[4*col + 0] /= sum;
        pw[4*col + 1] /= sum;
        pw[4*col + 2] /= sum;
        pw[4*col + 3] /= sum;
    }
}
