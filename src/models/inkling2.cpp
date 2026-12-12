#include "../../ggml/src/ggml-opencl/fa_port_gate.h"   // 0194: fa_port_layer_attaches, pure
#include "models.h"
#include <mutex>
#include <map>
#include <string>
#include "../llama-memory-hybrid-iswa.h"

#include <cstdlib>
#include <map>
#include <string>

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    return ggml_norm_clip(ctx0, cur, scale, threshold, 1e-6f);
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

ggml_tensor * llama_model_inkling2::graph::res_stack_tensor() {
    if (!res_stack) {
        const int64_t block  = hparams.attn_res_block_size;
        const int64_t n_slot = (model.n_layer_physical() + block - 1) / block + 1;
        res_stack = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, n_slot, n_tokens);
        // the stack is only read through views; a direct consumer anchors it on the backend
        ggml_build_forward_expand(gf, ggml_sum_rows(ctx0, res_stack));
    }
    return res_stack;
}

// the stack rows hold the block residuals newest first, the last row holds the current input
void llama_model_inkling2::graph::write_res_block(ggml_tensor * block, int j) {
    ggml_tensor * stack  = res_stack_tensor();
    const int64_t n_slot = stack->ne[1] - 1;
    GGML_ASSERT(j < n_slot);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
        ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens),
        ggml_view_3d(ctx0, stack, n_embd, 1, n_tokens, stack->nb[1], stack->nb[2], (n_slot - 1 - j)*stack->nb[1])));
}

// the arm's switch, read once: unset is on, the production unit's value; 0 or off turns it off.
// The name is the OpenCL arm's, but the emission is not gated to a backend: with it set the
// graph carries GGML_OP_DEPTH_MIX on every backend, the CPU op serves it there (that is the
// host's knob-on / knob-off logit check), and another GPU backend sends the node to the CPU.
static bool inkling2_depth_mix_on() {
    static const bool on = ggml_depth_mix_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DEPTH_MIX));
    return on;
}

// the folded output norm, on with the arm; GGML_OPENCL_DEPTH_MIX=nofold keeps the norms nodes
static bool inkling2_depth_mix_fold_on() {
    static const bool on = ggml_depth_mix_fold_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DEPTH_MIX));
    return on;
}

// column `col` of a mix result as [n_embd, n_tokens], whichever form produced it. The two
// layouts differ: the chain's is [n_embd, nq, n_tokens] (a column strided, copied here, the
// expression the graph always had), the arm's is [n_embd, n_tokens, nq] (a column's token
// block contiguous, a view). Every reader of a mix result's columns goes through this one
// place: the loop model's message() read the arm's dst with the chain's strides, a whole
// column block a token, and the copy's kernel left the buffer (the card's page fault).
static ggml_tensor * inkling2_mix_column(ggml_context * ctx, ggml_tensor * mixed, int64_t col, int64_t n_embd, int64_t n_tokens) {
    if (mixed->op == GGML_OP_DEPTH_MIX) {
        return ggml_depth_mix_column(ctx, mixed, col);
    }
    // the chain's mix() returns [n_queries, n_embd, n_tokens] since upstream 396ed2cce (the scores as src0): column
    // col is every n_queries-th value, read as upstream's readers read it (a view, its copy, the 2-D shape)
    ggml_tensor * view = ggml_view_3d(ctx, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], col*mixed->nb[0]);
    GGML_ASSERT(ggml_view_within_src(view));
    return ggml_reshape_2d(ctx, ggml_cont(ctx, view), n_embd, n_tokens);
}

// one DOWNGRADE line a key: the reason the arm did not take this call's shapes
static void inkling2_depth_mix_refused(const char * why) {
    static std::map<std::string, int> told;
    std::string key = std::string("reason=") + why;
    if (told[key]++ == 0) {
        LLAMA_LOG_WARN("DOWNGRADE src=llama op=DEPTH_MIX path=chain %s\n", key.c_str());
    }
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
// knobs: GGML_OPENCL_DEPTH_MIX=1 emits one ggml_depth_mix for T > 1 where the shapes the
// graph hands it are eligible (ggml_depth_mix_refuse), and `norm_w` folds the output
// column's RMSNorm into it (the reference's NORM variant; the value "nofold" keeps the
// norm a node). Unset is on, the production unit's value; 0 or off: the chain below is emitted
// node for node as today.
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query,
        ggml_tensor * stack, ggml_tensor * norm_w) {
    if (!stack) {
        stack = res_stack_tensor();
    }

    const int64_t n_slot  = stack->ne[1] - 1;
    const int64_t n_block = (int64_t) blocks.size();
    GGML_ASSERT(n_block + 1 <= stack->ne[1]);

    // k = 0 (the first block's ffn mix) has no block rows to read: the chain serves it
    if (inkling2_depth_mix_on() && n_tokens > 1 && n_block >= 1) {
        // the block rows of the store, cur as the last state (no copy into the store's last
        // row), the query as a 2-D row set (no repeat over the tokens)
        ggml_tensor * bview = ggml_view_3d(ctx0, stack, n_embd, n_block, n_tokens,
                stack->nb[1], stack->nb[2], (n_slot - n_block)*stack->nb[1]);
        // a 1-D weight is one column: reshape_2d is a view, the row step is never read
        ggml_tensor * q = ggml_n_dims(query) < 2 ? ggml_reshape_2d(ctx0, query, n_embd, 1) : query;
        ggml_tensor * nw = inkling2_depth_mix_fold_on() ? norm_w : nullptr;
        if (nw && ggml_n_dims(nw) < 2) {
            nw = ggml_reshape_2d(ctx0, nw, n_embd, 1);
        }
        const char * why = ggml_depth_mix_refuse(bview, cur, q, nw);
        if (why == nullptr) {
            return ggml_depth_mix(ctx0, bview, cur, q, nw, 1e-6f, hparams.f_norm_rms_eps, 1.0f/sqrtf(n_embd));
        }
        inkling2_depth_mix_refused(why);
    }

    // cur goes to the last row, the blocks are already in their rows from the block starts
    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
        ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens),
        ggml_view_3d(ctx0, stack, n_embd, 1, n_tokens, stack->nb[1], stack->nb[2], n_slot*stack->nb[1])));

    ggml_tensor * states = ggml_view_3d(ctx0, stack, n_embd, n_block + 1, n_tokens,
            stack->nb[1], stack->nb[2], (n_slot - n_block)*stack->nb[1]);
    states = ggml_rms_norm(ctx0, states, 1e-6f);

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states))); // [n_queries, n_embd, n_tokens]
}

// 0296: the switch's mode, read once a process: 0 off, 1 the dynamic-tap sites in the x layout (item C3), 2 every
// conv site in the direct layout. Item C3's switch is the mode's not-off: in mode 2 its op serves the dynamic-tap
// sites the direct layout refuses.
static int inkling2_dyn_conv_mode() {
    static const int mode = ggml_dyn_conv_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DYN_CONV));
    return mode;
}
static bool inkling2_dyn_conv_on() {
    return inkling2_dyn_conv_mode() != 0;
}
// 0294: the layer's backend declares the op through its registry (the loop control's guard)
static bool inkling2_dyn_conv_layer_declares(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && ggml_backend_reg_get_proc_address(reg, GGML_DYN_CONV_CAPABILITY_PROC) != nullptr;
}
// one DOWNGRADE line a key a process: why a dynamic-tap site kept the chain
static void inkling2_dyn_conv_refused(const std::string & key) {
    static std::mutex said_mu;
    static std::map<std::string, int> said;
    bool say = false;
    {
        std::lock_guard<std::mutex> lock(said_mu);
        say = said[key]++ == 0;
    }
    if (say) {
        LLAMA_LOG_WARN("DOWNGRADE src=llama op=DYN_CONV path=chain %s\n", key.c_str());
    }
}

// 0296: one DOWNGRADE line a key a process: why a site in mode 2 is not the direct op (path=concat: the site as mode 1
// builds it), or why the direct op does not take the layer's stream (path=add: the chain's ADD after the op)
static void inkling2_dyn_conv_direct_refused(const std::string & key) {
    static std::mutex said_mu;
    static std::map<std::string, int> said;
    bool say = false;
    {
        std::lock_guard<std::mutex> lock(said_mu);
        say = said[key]++ == 0;
    }
    if (say) {
        LLAMA_LOG_WARN("DOWNGRADE src=llama op=DYN_CONV_DIRECT %s\n", key.c_str());
    }
}
// 0296: whether a conv site's result already holds the layer's residual stream (the direct op took it as its source
// 4): build_layer() then skips its ADD of the stream
static bool inkling2_conv_took_stream(const ggml_tensor * y, const ggml_tensor * stream) {
    return stream != nullptr && y->op == GGML_OP_DYN_CONV && y->src[4] == stream;
}

// 0362: the conv state store as one op (C5, GGML_OP_CONV_STATE_STORE). Its switch, read once a process through patch
// 0274's helper: unset is off, 1 one op a layer, site one op a site.
static int inkling2_conv_store_mode() {
    static const int mode = ggml_conv_store_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_CONV_STORE));
    return mode;
}
// one DOWNGRADE line a key a process: why a layer kept each site's own store
static void inkling2_conv_store_refused(const std::string & key) {
    static std::mutex said_mu;
    static std::map<std::string, int> said;
    bool say = false;
    {
        std::lock_guard<std::mutex> lock(said_mu);
        say = said[key]++ == 0;
    }
    if (say) {
        LLAMA_LOG_WARN("DOWNGRADE src=llama op=CONV_STORE path=set-rows %s\n", key.c_str());
    }
}
// whether a layer's sites store through the op: the switch on, a verify or decode step (fewer than n_rs_seq + n_cols
// tokens a sequence; a prompt chunk keeps each site's store, and prints nothing), and the layer's backend
// declares the op through its registry. GGML_CONV_STORE_RED 20-25 (test-only hooks) drop that guard; 25 also takes
// the boundary's ubatch.
static bool inkling2_conv_store_takes(ggml_backend_dev_t dev, int64_t n_seq_tokens, uint32_t n_rs_seq, int64_t n_cols) {
    if (inkling2_conv_store_mode() == 0) {
        return false;
    }
#if defined(GGML_CONV_STORE_RED) && GGML_CONV_STORE_RED == 25
    const bool chunk = n_seq_tokens > (int64_t) n_rs_seq + n_cols;    // the red case: the boundary's ubatch taken
#else
    const bool chunk = n_seq_tokens >= (int64_t) n_rs_seq + n_cols;
#endif
    if (chunk) {
        return false;
    }
#if defined(GGML_CONV_STORE_RED) && GGML_CONV_STORE_RED >= 20
    const bool declares = true;
#else
    bool declares = false;
    if (dev != nullptr) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        declares = reg != nullptr && ggml_backend_reg_get_proc_address(reg, GGML_CONV_STORE_CAPABILITY_PROC) != nullptr;
    }
#endif
    if (!declares) {
        inkling2_conv_store_refused(std::string("reason=layer-backend device=") + (dev ? ggml_backend_dev_name(dev) : "none"));
    }
    return declares;
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * stream,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset,
        int il) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    // 0296: mode 2 (GGML_OPENCL_DYN_CONV=direct), every site: the op in the direct layout reads cur and the history
    // where they lie and, at a post site, takes the layer's stream (`stream`, null elsewhere), when the layer's device
    // declares the op and the shared rule takes the shapes; the conv state store gets the small source. A refused
    // stream: the op without it, build_layer()'s ADD after it. Otherwise the site as mode 1 builds it, after one line a
    // key. GGML_CONV_DIRECT_RED 20 (a test-only hook) drops the guard.
    if (inkling2_dyn_conv_mode() == 2) {
        ggml_backend_dev_t dev = model.dev_layer(il);
#if defined(GGML_CONV_DIRECT_RED) && GGML_CONV_DIRECT_RED == 20
        const bool declares = true;
#else
        const bool declares = inkling2_dyn_conv_layer_declares(dev);
#endif
        if (!declares) {
            inkling2_dyn_conv_refused(std::string("reason=layer-backend device=") + (dev ? ggml_backend_dev_name(dev) : "none"));
        } else {
            const char * why = ggml_dyn_conv_direct_refuse(cur, past, weight, dynamic, stream);
            if (why != nullptr && std::string(why) == "stream") {
                inkling2_dyn_conv_direct_refused("path=add reason=stream");
                stream = nullptr;
                why = ggml_dyn_conv_direct_refuse(cur, past, weight, dynamic, stream);
            }
            if (why == nullptr) {
                if (conv_store_layer) {
                    // 0362: the layer's store op writes this site's windows from cur and the history (build_layer)
                    conv_store_sites.push_back({ cur, past, nullptr, (size_t) offset*(n_conv - 1)*ggml_element_size(state) });
                } else {
                    build_conv_state_store(inp, state, llm_graph_conv_store_src(ctx0, past, cur, n_seq_tokens, n_seqs, cparams.n_rs_seq),
                            n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));
                }
                return ggml_dyn_conv_direct(ctx0, cur, past, weight, dynamic, stream, 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
            }
            inkling2_dyn_conv_direct_refused(std::string("path=concat reason=") + why);
        }
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    if (conv_store_layer) {
        // 0362: the layer's store op writes this site's windows (build_layer); x stays the conv's own input
        conv_store_sites.push_back({ cur, past, x, (size_t) offset*(n_conv - 1)*ggml_element_size(state) });
    } else {
        build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));
    }

    // 0294: a dynamic-tap site as one op when the switch is on, the layer's device declares the op and the rule
    // takes the shapes; otherwise the chain below, node for node, after one line a key. GGML_DYN_CONV_RED 20 (a
    // test-only hook) drops the guard.
    if (dynamic && inkling2_dyn_conv_on()) {
        ggml_backend_dev_t dev = model.dev_layer(il);
#if defined(GGML_DYN_CONV_RED) && GGML_DYN_CONV_RED == 20
        const bool declares = true;
#else
        const bool declares = inkling2_dyn_conv_layer_declares(dev);
#endif
        if (!declares) {
            inkling2_dyn_conv_refused(std::string("reason=layer-backend device=") + (dev ? ggml_backend_dev_name(dev) : "none"));
        } else {
            const char * why = ggml_dyn_conv_refuse(x, weight, dynamic);
            if (why == nullptr) {
                return ggml_dyn_conv(ctx0, x, weight, dynamic, 1.0f/sqrtf(2*n_conv + 1));
            }
            inkling2_dyn_conv_refused(std::string("reason=") + why);
        }
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_build_forward_expand(gf, out);

    return out;
}

// 0221: the loop controller's arm. GGML_OPENCL_LOOP_CONTROL set (ggml_loop_control_mode != 0)
// emits one ggml_loop_control for a batch of at least the switch's least row count (0226,
// ggml_loop_control_min_rows: 1 for "1" / "f32" / "all-layers" / "f32-onewg", so every decode
// step and every verify of a draft; 2 for "f32-t2"; 9, 0221's prompt batches only, for
// "f32-prompt" and "bf16") on a layer whose backend
// declares the op (GGML_LOOP_CONTROL_CAPABILITY_PROC through its registry; the FA port's layer
// guard, fa_port_layer_attaches): every other layer - the CPU, another GPU backend, a remote
// one, no device - keeps the chain, so a CPU-only run with the knob set builds the graph it
// builds without it. The value "all-layers" lifts the guard (the device-free knob-on check, the
// CPU serving the op with its reference, and the guard's red). Unset is f32, the production unit's
// value, and so is a text that is not a value (ggml_inkling_switch_env prints its one line); 0, off,
// false or no, and a layer the guard keeps off, stay on the chain below.
static int inkling2_loop_control_mode() {
    static const int mode = ggml_loop_control_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_LOOP_CONTROL));
    return mode;
}
// 0226: the least row count the op is emitted for; 0 (never) when the arm is off
static int inkling2_loop_control_min_rows() {
    static const int rows = inkling2_loop_control_mode() != 0 ? ggml_loop_control_min_rows(ggml_inkling_switch_env(GGML_INKLING_SWITCH_LOOP_CONTROL)) : 0;
    return rows;
}
static bool inkling2_loop_control_all_layers() {
    static const bool all = ggml_loop_control_all_layers(ggml_inkling_switch_env(GGML_INKLING_SWITCH_LOOP_CONTROL));
    return all;
}
static bool inkling2_loop_control_layer_attaches(ggml_backend_dev_t dev) {
    if (inkling2_loop_control_all_layers()) {
        return true;
    }
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && ggml_backend_reg_get_proc_address(reg, GGML_LOOP_CONTROL_CAPABILITY_PROC) != nullptr;
}
// a DOWNGRADE line a reason (and a device for the layer guard), the first few graph builds:
// the first builds of a context (the memory-fit passes) run with the log off, as the FA port's
static void inkling2_loop_control_refused(const void * gf, const std::string & key) {
    static std::mutex said_mu;
    static std::map<std::string, std::pair<const void *, int>> said;
    bool say = false;
    {
        std::lock_guard<std::mutex> lock(said_mu);
        auto & e = said[key];
        if (e.first != gf && e.second < 6) {
            e.first = gf; e.second++;
            say = true;
        }
    }
    if (say) {
        LLAMA_LOG_WARN("DOWNGRADE src=llama op=LOOP_CONTROL path=chain %s\n", key.c_str());
    }
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl, int il) {
    if (inkling2_loop_control_mode() != 0 && inkling2_loop_control_min_rows() >= 1 && n_tokens >= inkling2_loop_control_min_rows()) {
        ggml_tensor * w[3] = { loop.ctrl_down[ctrl], loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl] };
        // the chain's products go through build_lora_mm: an adapter, a Hadamard rotation or a
        // precision entry on one of the three weights changes them, so the chain serves those
        const char * plain = nullptr;
        for (ggml_tensor * t : w) {
            for (const auto & lora : *loras) {
                if (lora.first->get_weight(t) != nullptr) plain = "lora";
            }
            if (hdmd && hdmd->rot.find(t) != hdmd->rot.end()) plain = "hadamard";
            if (prec_policy.prec_acc.count(t) || prec_policy.prec_src1.count(t)) plain = "prec";
        }
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (plain != nullptr) {
            inkling2_loop_control_refused(gf, std::string("reason=") + plain);
        } else if (!inkling2_loop_control_layer_attaches(dev)) {
            inkling2_loop_control_refused(gf, std::string("reason=layer-backend device=") + (dev ? ggml_backend_dev_name(dev) : "none"));
        } else {
            const char * why = ggml_loop_control_refuse(cur, message, w[0], w[1], w[2]);
            if (why == nullptr) {
                return ggml_loop_control(ctx0, cur, message, w[0], w[1], w[2], 1e-6f);
            }
            inkling2_loop_control_refused(gf, std::string("reason=") + why);
        }
    }

    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    // messages is a mix result (inkling2-loop.cpp): the chain's [n_embd, LOOP_CTRL_COUNT,
    // n_tokens] or the arm's [n_embd, n_tokens, LOOP_CTRL_COUNT]
    auto message = [&](int ctrl) {
        return inkling2_mix_column(ctx0, messages, ctrl, n_embd, n_tokens);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    // 0362: the conv state store as one op (C5): decided here for the layer's four sites, emitted after the FFN-post one
    conv_store_layer = inkling2_conv_store_takes(model.dev_layer(il), ubatch.n_seq_tokens, cparams.n_rs_seq,
                                                 hparams.n_shortconv_l_cache - 1);
    conv_store_sites.clear();

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    bool attn_norm_fused = false;
    if (layer.attn_res_query) {
        // an SWA layer without messages norms the mixed column with one weight: the arm can
        // fold it. Full-attention layers have three weights (one per input), so they keep
        // their three norm nodes. A messages merge runs a controller between the mix and
        // the norm, so that path keeps its nodes too.
        const bool fuse_norm = !messages && is_swa;
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query, nullptr, fuse_norm ? layer.attn_norm : nullptr);
        attn_norm_fused = mixed->op == GGML_OP_DEPTH_MIX && mixed->src[3] != nullptr;
        for (int j = 0; j < 3; ++j) {
            inputs[j] = inkling2_mix_column(ctx0, mixed, is_swa ? 0 : j, n_embd, n_tokens);
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j, il);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        if (!attn_norm_fused) {
            inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur = build_lora_mm(layer.wq, inputs[0]);
        ggml_tensor * Kcur = convolve(build_lora_mm(layer.wk, inputs[1]), layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), nullptr, state, history, recr, 0, il);
        ggml_tensor * Vcur = convolve(build_lora_mm(layer.wv, inputs[2]), layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), nullptr, state, history, recr, n_embd_k_gqa, il);
        ggml_tensor * Rcur = build_lora_mm(layer.attn_rel, inputs[0]);

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        auto * attn = inp->get_attn();

        const int64_t n_stream = (is_swa ? attn->self_attn_mask_swa : attn->self_attn_mask).raw->ne[3];
        ggml_tensor * rel_pos  = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;   // I32 [n_kv, n_tokens]

        ggml_tensor * sinks_tok = build_lora_mm(layer.attn_sink_proj, inputs[0]);   // [n_head, n_tokens]: the per-token logit
        ggml_tensor * sinks = sinks_tok;

        // project r on the bias table first, then gather by distance: only the gathered bias is n_kv x n_tokens x n_head
        ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

        // 0194: with the port off (0, off) the graph is exactly today's: the sink is folded into
        // every bin (the model's exp(s-t)/(1+sum exp(s-t)) identity) and the op gets a zero sink.
        // Unset is on, the production unit's value; with GGML_OPENCL_FA_PORT=1 the sink is
        // unfolded - the table is bias only (the pad bin is then zero) and the logit is the
        // port's initial (m, l) at src[18] -, because the port's far-key skip must not lose
        // the sink (review finding 1).
        // It is a prompt batch's graph only (more than 8 rows, one stream): a decode or
        // verify step keeps today's graph and today's kernels whatever the knob says.
        static const bool port_env = fa_port_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FA_PORT)) != 0;
        // The port decides visibility by compares (key position <= query position, and
        // inside the window): that is a causal mask and the standard sliding window, so any
        // other attention keeps today's graph.
        // And it is built only for a layer whose backend declares that it reads the port's
        // sources (fa_port_gate.h: fa_port_layer_attaches). Every other layer - another GPU
        // backend, a remote one, the CPU - gets today's graph: a backend that knows the indexed
        // bias but not these sources would read the port's table as its own. Each layer
        // decides for itself, and a layer that is not the port's references none of the
        // port's tensors. GGML_OPENCL_FA_PORT_RED=5 is the red: the form before this guard.
        // GGML_OPENCL_FA_PORT_TRACE=1 logs the decision a layer.
        static const bool port_guard = [] {
            const char * e = getenv("GGML_OPENCL_FA_PORT_RED");
            return !(e != nullptr && atoi(e) == 5);
        }();
        static const bool port_trace = [] {
            const char * e = getenv("GGML_OPENCL_FA_PORT_TRACE");
            return e != nullptr && atoi(e) != 0;
        }();
        const bool port_shape = port_env && cparams.flash_attn && cparams.causal_attn &&
                                hparams.swa_type == LLAMA_SWA_TYPE_STANDARD && n_tokens > 8 && n_stream == 1;
        const bool port_on = port_shape && fa_port_layer_attaches(model.dev_layer(il), port_guard ? 1 : 0) != 0;
        if (port_trace && port_env) {
            ggml_backend_dev_t tdev = model.dev_layer(il);
            LLAMA_LOG_WARN("FA_PORT_TRACE layer=%d rows=%d device=%s sources=%s\n", il, (int) n_tokens,
                           tdev ? ggml_backend_dev_name(tdev) : "none", port_on ? "attached" : "none");
        }
        if (port_shape && !port_on) {
            // a line a device name, the first few graph builds that refuse a layer on it: not
            // once only, because the first builds of a context (the memory-fit passes) run with
            // the log off and a once-only line would be lost there
            static std::mutex said_mu;
            static std::map<std::string, std::pair<const void *, int>> said;   // device -> (last graph, lines)
            ggml_backend_dev_t ddev = model.dev_layer(il);
            const std::string dname = ddev ? ggml_backend_dev_name(ddev) : "none";
            bool say = false;
            {
                std::lock_guard<std::mutex> lock(said_mu);
                auto & e = said[dname];
                if (e.first != (const void *) gf && e.second < 6) {
                    e.first = gf; e.second++;
                    say = true;
                }
            }
            if (say) {
                LLAMA_LOG_WARN("DOWNGRADE src=llama op=FLASH_ATTN port=off reason=%s device=%s\n", "layer-backend", dname.c_str());
            }
        }

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        ggml_tensor * table_today = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));

        // today's table, the sink folded in: what the op gets when the port is off, and what a
        // refused port op falls back to. ggml_mul_mat emits it in the layout set_bias takes
        // ([n_bins, n_head, rows], the heads on dim 1, a row's bins contiguous), which every
        // indexed-bias kernel reads, so neither table needs a copy here. Only the dense
        // fallback, which gathers the table with get_rows, puts it head-major first: one copy
        // of it, built there and nowhere else. With the port on, the op takes the bias alone
        // (the sink unfolded, at src[18]) and this table is the settle drop's.
        if (!port_on) {
            table = table_today;
        }

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        // 0194: the port arm's inputs, handed to build_attn_mha so that they are on the op
        // before the layer's backend is asked whether it serves it: the positions and group
        // classes the kv-cache walk fills, the per-query sink logits (sinks_tok is
        // [n_head, n_tokens], head fastest: the layout the port kernel reads, no copy), and
        // the window (0 on a global layer).
        if (port_on) {
            fa_port_next.sinks_q = sinks_tok;
            fa_port_next.kpos    = is_swa ? inp->self_pos_k_swa : inp->self_pos_k;
            fa_port_next.qpos    = is_swa ? inp->self_pos_q_swa : inp->self_pos_q;
            fa_port_next.cflag   = is_swa ? inp->self_cflag_swa : inp->self_cflag;
            fa_port_next.rflag   = is_swa ? inp->self_rflag_swa : inp->self_rflag;
            fa_port_next.window  = is_swa ? (int32_t) hparams.n_swa : 0;
            // the table a settle drop hands back: the same layout as the port's, the sink folded in
            fa_port_next.table_today = table_today;
        }

        // flash attention takes the compact table and the indices, the dense gather stays
        // the fallback: with flash attention off, or on a backend that declines the op. The
        // gather itself is this tree's build_attn_mha (0146), so the model hands it the table
        // and the distance indices and builds no dense kq_b of its own.
        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, table, sinks, table, rel_pos,
                1.0f/sqrtf(n_embd_head), il);
        GGML_ASSERT(fa_port_next.sinks_q == nullptr && "the port's sources were not attached");

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, inputs[0])));
        // 0296: the stream the layer adds after this conv (none when the layer starts a residual block)
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr,
                ip % hparams.attn_res_block_size == 0 ? nullptr : inpSA, state, history, recr, 2*n_embd_k_gqa, il);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        write_res_block(inpSA, (int) blocks.size());
        blocks.push_back(inpSA);
    } else if (!inkling2_conv_took_stream(cur, inpSA)) {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    // the arm folds the ffn norm when no controller runs between the mix and it
    ggml_tensor * ffm = mix(blocks, cur, layer.ffn_res_query, nullptr, messages ? nullptr : layer.ffn_norm);
    cur = ggml_reshape_2d(ctx0, ffm, n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN, il);
    }
    if (!(ffm->op == GGML_OP_DEPTH_MIX && ffm->src[3] != nullptr)) {
        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
    }

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, ffn_inp, state, history, recr, 2*n_embd_k_gqa + n_embd, il);

    // 0362: the layer's conv state store (C5). The four sites tile the state row from channel 0 (K, V, attention-post,
    // FFN-post: convolve()'s offsets); mode 1 writes their windows with one op over the history's view of those
    // channels and the four inputs, mode site with one op a site over its own views. When the rule refuses: every
    // site's store as convolve() builds it without the op, after one line a key.
    if (conv_store_layer) {
        const int64_t n_cols    = hparams.n_shortconv_l_cache - 1;
        const int64_t K         = (int64_t) cparams.n_rs_seq + 1;
        const int     kw        = (int) std::min<int64_t>(ubatch.n_seq_tokens, K);
        const size_t  row_size  = state->nb[1];
        const size_t  plane     = (size_t) recr->mctx->get_size()*row_size;
        const size_t  cell_offs = (size_t) recr->mctx->get_head()*row_size;
        const size_t  ch_size   = (size_t) n_cols*ggml_element_size(state);
        GGML_ASSERT(conv_store_sites.size() == 4);
        int64_t n_ch = 0;
        for (const conv_store_site & site : conv_store_sites) {
            GGML_ASSERT(site.offs == (size_t) n_ch*ch_size);
            n_ch += site.cur->ne[0];
        }
        // build_conv_state_store's slot view of the channels [c0, c0 + C): [n_cols, K, C, S]
        auto slots_at = [&](int64_t c0, int64_t C) {
            return ggml_view_4d(ctx0, state, n_cols, K, C, ubatch.n_seqs, plane, ch_size, row_size,
                                cell_offs + (size_t) c0*ch_size);
        };
        std::vector<ggml_tensor *> stores;
        const char * why = nullptr;
        if (inkling2_conv_store_mode() == 1) {
            ggml_tensor * past  = ggml_view_3d(ctx0, history, n_cols, n_ch, ubatch.n_seqs, history->nb[1], history->nb[2], 0);
            ggml_tensor * slots = slots_at(0, n_ch);
            ggml_tensor * srcs[4] = { conv_store_sites[0].cur, conv_store_sites[1].cur, conv_store_sites[2].cur, conv_store_sites[3].cur };
            why = ggml_conv_state_store_refuse(slots, past, srcs, 4, kw);
            if (why == nullptr) {
                stores.push_back(ggml_conv_state_store(ctx0, slots, past, srcs, 4, kw));
            }
        } else {
            for (const conv_store_site & site : conv_store_sites) {
                ggml_tensor * src   = site.cur;
                ggml_tensor * slots = slots_at((int64_t) (site.offs/ch_size), site.cur->ne[0]);
                why = ggml_conv_state_store_refuse(slots, site.past, &src, 1, kw);
                if (why != nullptr) {
                    break;
                }
                stores.push_back(ggml_conv_state_store(ctx0, slots, site.past, &src, 1, kw));
            }
        }
        if (why == nullptr) {
            for (ggml_tensor * st : stores) {
                ggml_build_forward_expand(gf, st);
            }
        } else {
            for (const conv_store_site & site : conv_store_sites) {
                ggml_tensor * src = site.x != nullptr ? site.x
                        : llm_graph_conv_store_src(ctx0, site.past, site.cur, ubatch.n_seq_tokens, ubatch.n_seqs, cparams.n_rs_seq);
                build_conv_state_store(recr, state, src, n_cols, site.offs);
            }
            inkling2_conv_store_refused(std::string("reason=") + why);
        }
        conv_store_sites.clear();
    }
    cb(cur, "ffn_out", il);

    if (!inkling2_conv_took_stream(cur, ffn_inp)) {
        cur = ggml_add(ctx0, ffn_inp, cur);
        ggml_build_forward_expand(gf, cur);
    }
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    // the arm folds the output norm, as the reference's NORM variant does
    ggml_tensor * om = mix(blocks, cur, model.output_res_query, nullptr, model.output_norm);
    cur = ggml_reshape_2d(ctx0, om, n_embd, n_tokens);
    if (!(om->op == GGML_OP_DEPTH_MIX && om->src[3] != nullptr)) {
        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // DSpark target features: the last one is the final norm output of every token, taken before
    // inp_out_ids. With the folded depth mix that is the op's own output `om` ([n_embd, n_tokens, 1],
    // the same bytes as the reshape the lm head reads): a reshape view marked as an output does not
    // keep its source from being reused by ggml-alloc, the op's node does. Otherwise the norm node.
    res->t_layer_inp[n_layer] = cur->view_src == om ? om : cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
