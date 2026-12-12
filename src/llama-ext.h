#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Physical weight blocks, excluding MTP, for offload fitting. Repeated executions do not add weights.
LLAMA_API int32_t llama_model_n_layer_physical(const struct llama_model * model);

// ARC-LAB 0111: the weights the loader put in host memory because the device declined their
// op although their layer asked for a device buffer (tensor_buft_overrides, lazily read
// tensors and the input layer excluded), as "src=llama <key>\t<count>\n" lines, keys sorted:
// the format of ggml_backend_opencl_downgrades. Key: op=<probe op> type=<weight type>
// weight=<name, layer numbers as N> buft=<chosen buffer type> reason=device-declines; count:
// weights, summed over the models the process loaded. Writes at most size bytes (with the
// terminator) and returns the full length; buf may be null.
LLAMA_API size_t llama_placement_downgrades(char * buf, size_t size);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

// 0173: the device bytes expert cache i would take at `budget` bytes, from its own per-layer
// geometry and ranking (the same slot/bank/tail/gather allocation it makes at load), without
// allocating. 0 when i is out of range.
LLAMA_API size_t llama_model_expert_cache_projected_bytes(const struct llama_model * model, int i, size_t budget);

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// 0160: the driver's own card figure, for the spill guard. DRM_XE_DEVICE_QUERY_MEM_REGIONS on a
// render fd of this process's clients on the device: total is the region total allocations come
// out of, used is the device-wide figure (the kernel's objects and every client). process_vram0
// is this process's fdinfo residency, so used - process_vram0 is what other clients and the
// kernel hold. The bool is false when no region total is available (no drm/xe_drm.h at build,
// no client, a failed ioctl); the caller then uses the backend's memory_total (OpenCL's
// CL_DEVICE_GLOBAL_MEM_SIZE) and says so. A total with the perfmon-less used of 0 is still a
// driver figure and returns true with used_known false, so the caller can bound by the total
// with the other clients' share at 0. Not part of the loan's rule, which keeps its own probe.
struct llama_card_memory_data {
    bool   driver         = false;   // a driver figure answered
    size_t total          = 0;       // the VRAM region total, bytes
    bool   used_known     = false;
    size_t used           = 0;       // the device-wide used, bytes; 0 when not known
    size_t process_vram0  = 0;       // this process's fdinfo vram0 on the device, bytes; 0 unknown
    char   why[192]       = {};      // why not, or why used is not known
};
LLAMA_API bool llama_device_card_memory(ggml_backend_dev_t dev, struct llama_card_memory_data * out);

// 0160: the graph the context reserved at init, for the "runs" tier's start warning: node and
// split counts of the prompt (pp) and token (tg) graphs. -1 when not reserved (a training
// context has tg from pp).
struct llama_graph_stats {
    int32_t n_nodes_pp = -1;
    int32_t n_splits_pp = -1;
    int32_t n_nodes_tg = -1;
    int32_t n_splits_tg = -1;
};
LLAMA_API bool llama_context_graph_stats(const struct llama_context * ctx, struct llama_graph_stats * out);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// the attention memory's own oldest retained position. A hybrid memory's
// seq_pos_min() is the max over its parts and its recurrent cell sits at the
// newest position, so that value hides a sliding-window cache's oldest cell.
// With swa_full = false a prefix trim is exact only while the SWA cache still
// holds the keys below the next query's window (arcint's --llama-swa-window);
// the sequence id is the context's, -1 for a memory without attention layers.
LLAMA_API llama_pos llama_memory_attn_seq_pos_min(const llama_memory_t mem, llama_seq_id seq_id);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Write the expert cache's pending last graph to the routing trace, at a
// request's end (campaign expert-foresight). A no-op when the trace is off.
LLAMA_API void llama_expert_route_trace_flush(struct llama_context * ctx);

// skip copying the unmasked nextn rows to the host for the next decodes (the graph is unchanged): a
// caller that knows it will not read them (a draft context's prompt catch-up) saves the transfer
LLAMA_API void llama_set_embeddings_nextn_skip(struct llama_context * ctx, bool skip);

// 0218: a DSpark draft block of the trained size runs its Markov chain over its first n_steps draft rows
// only (the vLLM-XPU Inkling port drafts n of the block's rows: inkling_xpu/dspark.py, _block); the rows
// past them keep the unbiased base logits and are not drafts. 0 (the default): every row of the block.
// Another value is another graph (it is part of the reuse check).
LLAMA_API void llama_set_dspark_chain(struct llama_context * ctx, uint32_t n_steps);

// 0241: the DSpark Markov chain over a shortlist: each draft row's K best base logits (the head's own, by
// ggml_top_k_ordered: ties at the cut to the higher id, the candidates in ascending id order), the Markov
// correction over those K only, the argmax over them (ggml's rule: among equal maxima the highest id, independent
// of the candidates' order) and the id it maps to; the graph outputs the drafted ids, not the logits (read them
// with llama_get_dspark_ids; the block's rows need no logits outputs). The vLLM-XPU Inkling port's coding profile:
// INKLING2_DSPARK_SHORTLIST=256 (inkling_xpu/dspark.py, _block). 0 (the default): the full chain, node for node.
// Another value is another graph (part of the reuse check).
LLAMA_API void llama_set_dspark_shortlist(struct llama_context * ctx, uint32_t k);

// 0236: the full chain's drafted ids (the same Markov chain as 0241's, without a shortlist): each drafted row's pick
// is the graph's ARGMAX over its own logits (base + the Markov bias, softcapped as the chain caps them) — the same
// id the host's pick takes on the block's logits, the HIGHEST among equal maxima; the graph outputs the ids,
// [steps, n_blocks], and no logits (read them with llama_get_dspark_ids; the block's rows need no logits outputs,
// so the host copies none). The configurations the full chain's ids path does not serve (a confidence head,
// a d2t scatter, an LoRA fold, no rnn head, a bias width past the vocabulary) keep the logits path as they are.
// With a shortlist asked too, the shortlist's ids are the output. Off by default: another value is another graph
// (part of the reuse check).
LLAMA_API void llama_set_dspark_ids(struct llama_context * ctx, bool on);

// 0241/0236: the ids the last decode's DSpark chain drafted for sequence `seq` (up to n_max, in draft order): the
// shortlist's (0241), or the full chain's with llama_set_dspark_ids (0236); returns how many, or -1 when the last
// decode drafted none for it (no ids path, another sequence)
LLAMA_API int32_t llama_get_dspark_ids(struct llama_context * ctx, llama_seq_id seq, int32_t * out, int32_t n_max);

// 0243: the shortlist's probe, a measurement aid (off by default; it adds the full chain's GEMV and its ARGMAX over
// the vocabulary back to every step): with the shortlist on, every step also computes the id the full chain would
// draft on the same state. Another value is another graph (part of the reuse check).
LLAMA_API void llama_set_dspark_probe(struct llama_context * ctx, bool on);

// 0243: for the last decode's shortlist chain of sequence `seq`, in draft order: full[s] the full chain's pick of
// step s, inside[s] 1 when it is among that step's K candidates (else 0); returns how many (up to n_max), or -1
// when the last decode has no probe for it (probe off, no shortlist, another sequence)
LLAMA_API int32_t llama_get_dspark_probe(struct llama_context * ctx, llama_seq_id seq, int32_t * full, int8_t * inside,
                                         int32_t n_max);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
