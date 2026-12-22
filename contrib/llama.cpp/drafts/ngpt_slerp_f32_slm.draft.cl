// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// SLM-cached 2-pass variant of Dory's fused nGPT residual update
// (kernel_ngpt_slerp_f32, patch 0114, kernels/rms_norm.cl):
//
//   b = rms_norm(x, eps1) * s1,  t = a + (b - a) * w,  y = rms_norm(t, eps2) * s2
//
// Patch 0114 runs three loops over `n4 = ne00 / 4`:
//   pass 1: sum(x^2)
//   pass 2: read x, a, w -> compute t -> sum(t^2)
//   pass 3: RE-READ x, a, w -> RE-COMPUTE t -> store (t * r2) * s2
//
// For Dory1.0-4B (ne00 = 2560), the entire row `t` is only 10 KiB of f32
// (float4[640]). Staging `t` in local memory in pass 2 eliminates the third
// global read of x, a, w and the recomputation of t — bit-for-bit identical
// (same element arithmetic, same reduction order, same in-place safety when y
// aliases x or a because all reads finish before the final store pass).
//
// Integration notes:
//   - Add beside kernel_ngpt_slerp_f32 in kernels/rms_norm.cl.
//   - Host dispatch passes `local float4 * slm_t` sized `n4 * sizeof(float4)`
//     only when `n4 * sizeof(float4) <= max_local_mem_for_kernel` (e.g. <= 32 KiB
//     on Xe2), falling back to patch 0114's 3-pass kernel for wider rows.
//   - Verify with patch 0114's existing test-backend-ops cases (plain,
//     alpha_first, inplace) and red case GGML_OPENCL_FUSE_NGPT_RED=1.

#ifdef NGPT_SLERP_SLM_DRAFT_REFERENCE

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_32
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_ngpt_slerp_f32_slm(
        global char * src_x,
        ulong off_x,
        global char * src_a,
        ulong off_a,
        global char * src_w,
        ulong off_w,
        global char * dst,
        ulong off_d,
        int ne00,
        ulong nb_x,
        ulong nb_a,
        ulong nb_d,
        float eps1,
        float s1,
        float eps2,
        float s2,
        int red,
        local float * sum,
        local float4 * slm_t
) {
    const int row = get_group_id(0);
    global const float4 * x = (global const float4 *) (src_x + off_x + row * nb_x);
    global const float4 * a = (global const float4 *) (src_a + off_a + row * nb_a);
    global const float4 * w = (global const float4 *) (src_w + off_w);
    global float4 * y = (global float4 *) (dst + off_d + row * nb_d);
    const int n4   = ne00 / 4;
    const int lid  = get_local_id(0);
    const int lsz  = get_local_size(0);
    const uint sg  = get_sub_group_id();
    const uint nsg = get_local_size(0) / get_max_sub_group_size();

    // Pass 1: sum of squares of x
    float4 acc = 0.0f;
    for (int i = lid; i < n4; i += lsz) {
        const float4 v = x[i];
        acc += v * v;
    }
    float p = sub_group_reduce_add(acc.s0 + acc.s1 + acc.s2 + acc.s3);
    if (get_sub_group_local_id() == 0) {
        sum[sg] = p;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (uint k = 0; k < nsg; ++k) {
        tot += sum[k];
    }
    const float r1 = 1.0f / sqrt(tot / ne00 + eps1);
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: compute t once, cache in SLM, accumulate sum of squares of t
    acc = 0.0f;
    for (int i = lid; i < n4; i += lsz) {
        const float4 av = a[i];
        const float4 wv = red ? (float4)(1.0f) : w[i];
        const float4 t  = av + ((x[i] * r1) * s1 - av) * wv;
        slm_t[i] = t;
        acc += t * t;
    }
    p = sub_group_reduce_add(acc.s0 + acc.s1 + acc.s2 + acc.s3);
    if (get_sub_group_local_id() == 0) {
        sum[sg] = p;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    tot = 0.0f;
    for (uint k = 0; k < nsg; ++k) {
        tot += sum[k];
    }
    const float r2 = 1.0f / sqrt(tot / ne00 + eps2);

    // Store directly from SLM — no third global read of x, a, w or recompute of t
    for (int i = lid; i < n4; i += lsz) {
        y[i] = (slm_t[i] * r2) * s2;
    }
}

#endif // NGPT_SLERP_SLM_DRAFT_REFERENCE
