#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

// LoopCD's thinking gate as a context override (SPEC-looped-27b.md §4, the LoopCD work). The gate of the
// reference is omega != 0 and thinking on (looped_qwen38.py:1502-1518); a model that runs with thinking
// off never enters the block.
enum llama_loop_cd_thinking_state {
    LLM_LOOP_CD_THINKING_FILE = 0,   // run what the file says (loop.cd_thinking, the vendor's: on)
    LLM_LOOP_CD_THINKING_ON   = 1,
    LLM_LOOP_CD_THINKING_OFF  = 2,
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_ubatch_reserve; // the ubatch the buffers are reserved for (0: n_ubatch)
    uint32_t n_kv_reserve;    // the cells the compute buffers are reserved for, 0 = all (llama_context_params)
    uint32_t kv_resident_size = 0; // KV streaming: device bytes of the resident pages (0119-0122)
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    uint32_t loop_passes = 0;   // ARC-LAB qwen4exp_loop: passes of this context's graphs; 0 = the model's
    // ARC-LAB LoopCD: the numerical rails of the looped graph. Not artifact keys: what the file says the
    // model is, versus how hard this context guards it. 0 is off, and off is the graph without them.
    float    loop_cd_outlier_thresh = 0.0f; // LoopCD's massive-outlier rail, finite and >= 0
    float    loop_riccati_rho_guard = 0.0f; // the orbit damper's bound, 0 or in (0, 0.618034)
    // ARC-LAB qwen35_loop (the LoopCD work): LoopCD's thinking gate, per context, in the dory_loops style -
    // the file's loop.cd_thinking says what the model was trained with, this says what the next decodes
    // run. 0 asks the file; off closes the block, and a closed block is the graph without it to the bit
    // because the inert case returns the stream tensor itself. It is part of the graph's reuse key.
    uint8_t  loop_cd_thinking = 0;          // enum llama_loop_cd_thinking_state
    uint32_t dory_loops = 0;  // ARC-LAB 0118: Dory loop count of this context's graphs; 0 = the model's

    uint32_t dspark_chain = 0; // 0218: Markov steps a DSpark draft block runs (rows 1..n); 0 = every row of the block
    uint32_t dspark_shortlist = 0; // 0241: K > 0: the chain over each row's base top-K candidates, the drafted ids out; 0 = the full chain
    bool     dspark_probe     = false; // 0243: with the shortlist, every step's full-chain pick and the K candidates out too
    bool     dspark_ids       = false; // 0236: the full chain's drafted ids out (an in-graph ARGMAX), not the block's logits

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool fused_lid;          // the QSA indexer's scores by ggml_lightning_indexer (port: no auto probe here)
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
