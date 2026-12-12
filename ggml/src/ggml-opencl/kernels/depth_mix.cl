//------------------------------------------------------------------------------
// depth_mix
//------------------------------------------------------------------------------
// Inkling 2 Mini's depth attention as one launch: a token a work-group, fp32
// throughout, the states read once from global into registers and never written
// back. The reference's _mix_kernel (trellis-serve xpu/exl3xpu/inkling2/fused.py
// @8f8e2fcc) is the same algorithm, a token a program; its three-state read per
// call (NORM) is the traffic this form drops.
//
//   v_s   the k block rows of the store and cur (n_state = k + 1)
//   ss_s  sum of v_s^2 over n_embd, reduced over the work-group
//   inv_s 1 / sqrt(ss_s / n_embd + eps_states)
//   score[q][s] = scale * inv_s * (queries[q] . v_s), softmax over s
//   out[q]      = sum_s p[q][s] * inv_s * v_s (the NORMALIZED states are mixed, as the chain
//                 and the reference do), and with norm_w: * 1/sqrt(mean(out^2) + eps_out) * norm_w[q]
//
// n_embd is a multiple of DEPTH_MIX_LS and at most DEPTH_MIX_LS * DEPTH_MIX_EL,
// so a lane holds DEPTH_MIX_EL floats of each state; the state and element loops
// are unrolled over their maxima with a runtime guard, which keeps the register
// array's indices compile-time (a dynamic index would spill to scratch).

#define DEPTH_MIX_LS   256
#define DEPTH_MIX_STATE 7    // k <= 6 blocks, plus cur
#define DEPTH_MIX_Q     4
#define DEPTH_MIX_EL    9    // n_embd <= 256 * 9

// reduce np partial sums held at red[(off + p)*DEPTH_MIX_LS + lane]; 8 sub-groups of 32
// lanes take 8 quantities a round, a 5-step tree each. The result lands at
// red[(off + p)*DEPTH_MIX_LS].
static void depth_mix_reduce(local float * red, local float * tmp8, int np, int off, int lane) {
    const int sub = lane / 32;
    const int sl  = lane % 32;
    for (int base = 0; base < np; base += 8) {
        const int p = base + sub;
        float v = 0.0f;
        if (p < np) {
            for (int j = sl; j < DEPTH_MIX_LS; j += 32) {
                v += red[(off + p)*DEPTH_MIX_LS + j];
            }
        }
        tmp8[sub*32 + sl] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = 16; st >= 1; st >>= 1) {
            if (sl < st) {
                tmp8[sub*32 + sl] += tmp8[sub*32 + sl + st];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (sl == 0 && p < np) {
            red[(off + p)*DEPTH_MIX_LS] = tmp8[sub*32];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

kernel void kernel_depth_mix_f32(
        global char * blk,
        ulong         offb,
        ulong         nb1,
        ulong         nb2,
        global char * cur,
        ulong         offc,
        ulong         nbc1,
        global char * qry,
        ulong         offq,
        ulong         nbq1,
        global char * nw,
        ulong         offn,
        ulong         nbn1,
        int           has_nw,
        global char * dst,
        ulong         offd,
        ulong         nbd1,
        ulong         nbd2,
        int           ne0,
        int           k,
        int           nq,
        float         eps_states,
        float         eps_out,
        float         scale,
        local float * red
) {
    blk = blk + offb;
    cur = cur + offc;
    qry = qry + offq;
    // the norm weights sit at their own offset of the weights' buffer. Without this line the
    // fold multiplied by whatever the buffer starts with: the card's three with_norm op
    // cases, ERR ~2, every no-norm case right (README 0204-0207, card result 2)
#ifdef DEPTH_MIX_RED_NW
    (void) offn;   // the red case of that defect: the offset dropped again
#else
    nw  = nw  + offn;
#endif
    dst = dst + offd;

    const int t    = get_group_id(0);
    const int lane = get_local_id(0);
    const int el   = ne0 / DEPTH_MIX_LS;
    const int ns   = k + 1;
    const int np   = ns*(1 + nq);   // the first reduction's quantities; the norm's sit past them

#ifdef DEPTH_MIX_HOST_REPLAY
    static float tmp8[8*32];   // the host replay runs one work-group at a time
#else
    local float tmp8[8*32];
#endif

    // pass A: the states, one global read
    float x[DEPTH_MIX_STATE][DEPTH_MIX_EL];
    #pragma unroll
    for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
        if (s < ns) {
            global const float * src = (s < k)
                ? (global const float *)(blk + (ulong) s*nb1 + (ulong) t*nb2)
                : (global const float *)(cur + (ulong) t*nbc1);
            #pragma unroll
            for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                x[s][i] = (i < el) ? src[lane + i*DEPTH_MIX_LS] : 0.0f;
            }
        }
    }

    // sum of squares each state, and the query dots; partials into local
    #pragma unroll
    for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
        if (s < ns) {
            float v = 0.0f;
            #pragma unroll
            for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                if (i < el) {
                    v += x[s][i]*x[s][i];
                }
            }
            red[s*DEPTH_MIX_LS + lane] = v;
        }
    }
    #pragma unroll
    for (int q = 0; q < DEPTH_MIX_Q; ++q) {
        if (q < nq) {
            global const float * qp = (global const float *)(qry + (ulong) q*nbq1);
            #pragma unroll
            for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                if (s < ns) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                        if (i < el) {
                            d += x[s][i]*qp[lane + i*DEPTH_MIX_LS];
                        }
                    }
                    red[(ns + q*ns + s)*DEPTH_MIX_LS + lane] = d;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    depth_mix_reduce(red, tmp8, ns*(1 + nq), 0, lane);

    // the weights: every lane computes them from the reduced values, they are lane-invariant
    float inv[DEPTH_MIX_STATE];
    #pragma unroll
    for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
        if (s < ns) {
            inv[s] = rsqrt(red[s*DEPTH_MIX_LS] / (float) ne0 + eps_states);
        }
    }

    if (has_nw) {
        float outv[DEPTH_MIX_Q][DEPTH_MIX_EL];
        #pragma unroll
        for (int q = 0; q < DEPTH_MIX_Q; ++q) {
            if (q < nq) {
                float mx = -INFINITY;
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
                        mx = fmax(mx, scale*inv[s]*red[(ns + q*ns + s)*DEPTH_MIX_LS]);
                    }
                }
                float pw[DEPTH_MIX_STATE];
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
                        pw[s] = exp(scale*inv[s]*red[(ns + q*ns + s)*DEPTH_MIX_LS] - mx);
                        tot += pw[s];
                    }
                }
                // the weights on the RAW states: the softmax's p times the state's own 1/rms. The
                // chain mixes the NORMALIZED states (its rms_norm output feeds both products) and
                // so does the reference (pw = p / sum(p) * inv); without inv[s] this was a mix of
                // raw states, which a following norm does not undo (a per-state reweighting)
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
#ifdef DEPTH_MIX_RED_RAW
                        pw[s] = pw[s] / tot;            // the red case of that defect
#else
                        pw[s] = pw[s] / tot * inv[s];
#endif
                    }
                }
#ifdef DEPTH_MIX_RED
                // the red case every op case must fail, folded norm or not: the first state's
                // weight doubled changes the mix's direction, not its scale
                pw[0] = pw[0] * 2.0f;
#endif
                #pragma unroll
                for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                    if (i < el) {
                        float o = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                            if (s < ns) {
                                o += pw[s]*x[s][i];
                            }
                        }
                        outv[q][i] = o;
                    }
                }
            }
        }
        // the output norm: sum of squares over each column's whole row, reduced, then the weights
        #pragma unroll
        for (int q = 0; q < DEPTH_MIX_Q; ++q) {
            if (q < nq) {
                float v = 0.0f;
                #pragma unroll
                for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                    if (i < el) {
                        v += outv[q][i]*outv[q][i];
                    }
                }
                red[(np + q)*DEPTH_MIX_LS + lane] = v;   // np = ns * (1 + nq): the dot results' slots, not reused
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        depth_mix_reduce(red, tmp8, nq, np, lane);
        #pragma unroll
        for (int q = 0; q < DEPTH_MIX_Q; ++q) {
            if (q < nq) {
                const float onorm = rsqrt(red[(np + q)*DEPTH_MIX_LS] / (float) ne0 + eps_out);
                global const float * w = (global const float *)(nw + (ulong) q*nbn1);
                global float * o = (global float *)(dst + (ulong) q*nbd2 + (ulong) t*nbd1);
                #pragma unroll
                for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                    if (i < el) {
                        o[lane + i*DEPTH_MIX_LS] = outv[q][i] * onorm * w[lane + i*DEPTH_MIX_LS];
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int q = 0; q < DEPTH_MIX_Q; ++q) {
            if (q < nq) {
                float mx = -INFINITY;
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
                        mx = fmax(mx, scale*inv[s]*red[(ns + q*ns + s)*DEPTH_MIX_LS]);
                    }
                }
                float pw[DEPTH_MIX_STATE];
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
                        pw[s] = exp(scale*inv[s]*red[(ns + q*ns + s)*DEPTH_MIX_LS] - mx);
                        tot += pw[s];
                    }
                }
                // the weights on the RAW states: the softmax's p times the state's own 1/rms. The
                // chain mixes the NORMALIZED states (its rms_norm output feeds both products) and
                // so does the reference (pw = p / sum(p) * inv); without inv[s] this was a mix of
                // raw states, which a following norm does not undo (a per-state reweighting)
                #pragma unroll
                for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                    if (s < ns) {
#ifdef DEPTH_MIX_RED_RAW
                        pw[s] = pw[s] / tot;            // the red case of that defect
#else
                        pw[s] = pw[s] / tot * inv[s];
#endif
                    }
                }
#ifdef DEPTH_MIX_RED
                // the red case every op case must fail, folded norm or not: the first state's
                // weight doubled changes the mix's direction, not its scale
                pw[0] = pw[0] * 2.0f;
#endif
                global float * o = (global float *)(dst + (ulong) q*nbd2 + (ulong) t*nbd1);
                #pragma unroll
                for (int i = 0; i < DEPTH_MIX_EL; ++i) {
                    if (i < el) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < DEPTH_MIX_STATE; ++s) {
                            if (s < ns) {
                                acc += pw[s]*x[s][i];
                            }
                        }
                        o[lane + i*DEPTH_MIX_LS] = acc;
                    }
                }
            }
        }
    }
}
