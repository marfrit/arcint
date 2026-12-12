#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-cpu.h"   // 0295: ggml_graph_compute_with_ctx (the conv store cell)
#include "../ggml/src/ggml-opencl/ggml-opencl-cpy-route.h"   // lead 1b: the copy dispatch's rows predicate
#include "../ggml/src/ggml-opencl/ggml-opencl-conv-add.h"    // 0442: the conv + add fusion's rule (the conv-add cell)
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"   // 0442: the model's attention kinds (the conv-add cell)
#include "../src/llama-graph.h"   // 0274/0295: llm_graph_view_in_source, llm_graph_conv_store_src
#include "../src/llama-memory-hybrid.h"        // 0362: every plane of the recurrent state (the conv store's bytes cell)
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-memory-recurrent.h"
#include "../ggml/src/ggml-backend-impl.h"   // the CPU device's registry, given the merged q/k/v capability
#include "../ggml/src/ggml-opencl/qkv_fuse_gate.h" // the arm's gate, the knob and the capability name

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --rs-rollback            Check the recurrent-state rollback on the CPU: n_rs_seq 1..8, batches of 1..16 tokens,\n");
    LOG("                           every rollback depth, one and two sequences; -b puts the layers on that device\n");
    LOG("  --rs-cell <n_rs> <n>     The same for one n_rs_seq and one batch size\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --switch-cell            The four Inkling switches as the product's reader sites read them: the reserved\n");
    LOG("                           graph's nodes and the model's own lines at 1, 2, 9 and 16 rows, on the CPU\n");
    LOG("  --dyn-conv-cell          GGML_OPENCL_DYN_CONV as the model's reader site reads it: the reserved graph's\n");
    LOG("                           nodes at 1, 4 and 16 rows and the model's own lines; -b puts the layers on that device\n");
    LOG("  --conv-add-cell          The OpenCL conv + add fusion's rule on the reserved graph's SSM_CONV nodes at 1, 4 and\n");
    LOG("                           16 rows: each plan's verdict, the lifted nodes and the refusals, on the CPU\n");
    LOG("  --conv-store-cell        The conv state store's small source in the direct layout against the full CONCAT:\n");
    LOG("                           the bytes of every window the store reads, n_rs_seq 0 and 3, 1..8 and 1024 tokens\n");
    LOG("  --conv-store-group-cell  GGML_OPENCL_CONV_STORE as the model's reader site reads it: the reserved graph's\n");
    LOG("                           store nodes at 1..6 and 64 rows (n_rs_seq 3) and the model's own lines; -b puts the\n");
    LOG("                           layers on that device\n");
    LOG("  --conv-store-bytes-cell  Every byte of every plane of the recurrent state after a prefix and one batch,\n");
    LOG("                           n_rs_seq 0, 3 and 7, 1 .. n_rs_seq + 2 tokens, one and two sequences, as a hash a\n");
    LOG("                           cell (one process a switch text); -b puts the layers on that device\n");
    LOG("  --fa-port-cell           The FA port's sources on the model path: the reserved graph's nodes at 1, 2, 9\n");
    LOG("                           and 16 rows, on the CPU; the runner sets GGML_OPENCL_FA_PORT (and the RED guard text)\n");
    LOG("  --res-copy-cell         The residual-stack writes take the copy dispatch's rows form: the copies\n");
    LOG("                           that write a stack row, how many carry equal shapes on both sides, on the CPU\n");
    LOG("  --qkv-arm-cell          The merged q/k/v matvec's arm on the gpt-oss model path: the CPU device's\n");
    LOG("                           registry answers the capability name (the card's state), the graph is built at\n");
    LOG("                           1, 2 and 20 rows and the arm's logits are compared to the chain's\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_embd_override = 0,
                                     const uint32_t gate_rank_override = 0, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    // 0274: the switch cell needs an n_embd both fused arms accept (ggml_depth_mix_refuse and
    // ggml_loop_control_refuse want a whole 256-wide lane set). Only that cell passes the argument:
    // every other mode's model is built with today's geometry, byte for byte.
    if (n_embd_override != 0 && (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP)) {
        n_embd = n_embd_override;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == 1 ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(loop ? 1 : 2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(gate_rank_override != 0 ? gate_rank_override : 8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));

        std::vector<uint32_t> values(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            values[i] = i % 2 == 0;
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, values);
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(gate_rank_override != 0 ? gate_rank_override : 8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    const bool inkling = arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP;
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(inkling ? 4 : 3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : arch == LLM_ARCH_INKLING2 ? 2 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        inkling ? 0.2f : 4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, inkling ? 0.3f : 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_DORY) {
        return false; // the generic fixture carries no recurrence metadata (input/recurrent/output counts, pattern, RoPE profile)
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_QWEN4EXP_LOOP || arch == LLM_ARCH_QWEN35_LOOP) {
        return false; // the generic fixture writes no loop metadata and no adapter tensors, and the model saver refuses the arch — tests/test-qwen4exp-loop.cpp and tests/test-qwen35-loop.cpp carry the coverage
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

// 0274: the switch cell. Inkling 2 Mini's four environment switches are read by the model's own
// reader sites (src/models/inkling2.cpp) and by the graph inputs (src/llama-graph.cpp) into
// function-local statics, so ONE process reads ONE text: a caller that walks texts runs one
// process a text. This mode carries no parse of its own, no getenv and no setenv - it prints what
// the reserved graph holds and what the model's own lines say, so the value asserted is the value
// the product computes. The model is the file's tiny inkling2_loop one, with no device (every
// layer is the CPU's, so the loop arm's and the port's layer guards refuse), a context with flash
// attention enabled and n_ubatch 64. One line a row count, then the WARN lines of the whole run.
struct switch_cell_log {
    std::string              pending;   // a line the callback has not finished
    std::vector<std::string> rows;      // the lines since the last clear: one row count
    std::vector<std::string> all;       // every line of the run, model and context creation included

    void add(const char * text) {
        pending += text;
        size_t pos;
        while ((pos = pending.find('\n')) != std::string::npos) {
            const std::string line = pending.substr(0, pos);
            pending.erase(0, pos + 1);
            rows.push_back(line);
            all.push_back(line);
        }
    }

    void flush() {
        if (!pending.empty()) {
            rows.push_back(pending);
            all.push_back(pending);
            pending.clear();
        }
    }

    void clear() {
        flush();
        rows.clear();
    }
};

static switch_cell_log g_switch_cell_log;

static bool switch_cell_says(const std::vector<std::string> & lines, const char * prefix) {
    for (const std::string & line : lines) {
        if (line.rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

static int test_switch_cell(const size_t seed, const float stdev) {
    // n_embd 256 and the op's own gate rank: both fused arms want a whole 256-wide lane set
    // (ggml_depth_mix_refuse and ggml_loop_control_refuse, the "d-lanes" row), and the loop arm's
    // down product wants GGML_LOOP_CONTROL_RANK rows (its "rank" row). Today's tiny model is
    // refused on both before the switch's text is ever consulted, so the node counts could not
    // move. Only this cell passes the two arguments; every other mode's model keeps its geometry.
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_INKLING2_LOOP, true, 256, GGML_LOOP_CONTROL_RANK);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[1] = { nullptr };   // no device: every layer stays the CPU's
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    // ONE context a row count, kept alive to the end: the model's two refusal lines are printed at
    // most once per graph a key (inkling2.cpp:390-396 and :600-608 keep the last graph pointer), and
    // every reserve of one context reuses that context's graph result, so a context prints a line
    // once and the next context's first reserve prints it again. The row's window is cleared before
    // the context is created, so the construction reserves of that context belong to its row.
    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 2u, 9u, 16u }) {
        g_switch_cell_log.clear();

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_ubatch_reserve = 1;   // the construction reserves stay one row: the port's line
                                           // belongs to the row count, not to a 64-row probe
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }

        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int depth_mix = 0, folded = 0, loop_control = 0;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_DEPTH_MIX) {
                depth_mix++;
                folded += node->src[3] != nullptr ? 1 : 0;   // the folded norm weight
            }
            if (node->op == GGML_OP_LOOP_CONTROL) {
                loop_control++;
            }
        }
        g_switch_cell_log.flush();
        const int lc_refused = switch_cell_says(g_switch_cell_log.rows,
                "DOWNGRADE src=llama op=LOOP_CONTROL path=chain reason=layer-backend device=CPU") ? 1 : 0;
        const int port_refused = switch_cell_says(g_switch_cell_log.rows,
                "DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend device=CPU") ? 1 : 0;
        printf("switch-cell rows=%u depth_mix=%d folded=%d loop_control=%d lc_refused=%d port_refused=%d\n",
               rows, depth_mix, folded, loop_control, lc_refused, port_refused);
        fflush(stdout);
        ctxs.push_back(std::move(lctx));   // its graph must stay allocated: a freed address can be
                                           // handed to the next context and silence its line
    }

    g_switch_cell_log.flush();
    std::vector<std::string> warns;
    for (const std::string & line : g_switch_cell_log.all) {
        if (line.find(" is not a value ") != std::string::npos) {
            warns.push_back(line);
        }
    }
    printf("switch-cell warn=%zu\n", warns.size());
    for (const std::string & line : warns) {
        printf("switch-cell line: %s\n", line.c_str());
    }
    fflush(stdout);
    return 0;
}

// 0442: the OpenCL conv + add fusion's rule (ggml-opencl-conv-add.h) on the product's own graph. The model is the
// file's tiny inkling2_loop one; the CPU reserves its graph as convolve() builds it (no device: the dynamic-tap
// sites keep their chain, GGML_OPENCL_DYN_CONV unset), and the rule is the backend's, pure, called on each SSM_CONV
// node of that graph. One line a row count: the SSM_CONV nodes, the plans that fuse, of them the ones whose ADD is
// right behind the conv's RESHAPE (the rule before 0442 took only those) and the ones with nodes lifted, and the
// refusals; then a line a refusal reason and a line a distinct sequence of lifted ops, with the check that the last
// lifted node is the ADD's residual and that none of them reads the conv or its RESHAPE.
static int test_conv_add_cell(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_INKLING2_LOOP, true);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };   // none: every layer stays the CPU's
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    // what the counts below must be, from the loaded model (its loop's layer slots included): four convolutions a layer,
    // two of them (K and V) with dynamic taps on a full-attention layer
    const int n_layer = llama_model_n_layer(model.get());
    int n_full = 0;
    for (int il = 0; il < n_layer; il++) {
        n_full += !model->hparams.is_swa(il);
    }
    printf("conv-add-cell model layers=%d full=%d\n", n_layer, n_full);

    // whether the graph allocator gave two tensors of one graph shared memory
    const auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * xd = (const char *) x->data;
        const char * yd = (const char *) y->data;
        return xd != nullptr && yd != nullptr && xd < yd + ggml_nbytes(y) && yd < xd + ggml_nbytes(x);
    };

    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 4u, 16u }) {
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx            = 0;
        ctx_params.n_threads        = 4;
        ctx_params.n_threads_batch  = 4;
        ctx_params.n_ubatch         = 64;
        ctx_params.n_ubatch_reserve = 1;
        ctx_params.flash_attn_type  = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }
        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        // the real graph allocator's addresses for the whole graph, buffer reuse included
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            LOG_ERR("%s: failed to allocate the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int alloc_launches = 0, alloc_src = 0, alloc_add = 0, alloc_refuse = 0;
        int ssm_conv = 0, fuse = 0, adjacent = 0, lifted = 0, refuse = 0, none = 0, bad_lift = 0;
        std::map<std::string, int> reasons;
        std::map<std::string, int> lifts;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            if (ggml_graph_node(gf, i)->op != GGML_OP_SSM_CONV) {
                continue;
            }
            ssm_conv++;
            const ggml_cl_conv_add_plan plan = ggml_cl_conv_add_match(gf, i);
            if (plan.verdict == GGML_CL_CONV_ADD_REFUSE) {
                refuse++;
                reasons[plan.reason != nullptr ? plan.reason : "null"]++;
                continue;
            }
            if (plan.verdict != GGML_CL_CONV_ADD_FUSE) {
                none++;
                continue;
            }
            fuse++;
            const int first = (plan.i_view >= 0 ? plan.i_view : i) + 1;
            if (plan.i_add == first) {
                adjacent++;
                continue;
            }
            lifted++;
            const ggml_tensor * conv = ggml_graph_node(gf, i);
            const ggml_tensor * view = ggml_graph_node(gf, plan.i_view);
            std::string sig;
            for (int k = first; k < plan.i_add; k++) {
                const ggml_tensor * h = ggml_graph_node(gf, k);
                sig += std::string(sig.empty() ? "" : " ") + ggml_op_name(h->op);
                if (ggml_cl_conv_add_reads(h, conv) || ggml_cl_conv_add_reads(h, view)) {
                    bad_lift++;
                }
            }
            if (ggml_graph_node(gf, plan.i_add - 1) != plan.residual) {
                bad_lift++;
            }
            lifts[sig]++;
            const ggml_tensor * add = ggml_graph_node(gf, plan.i_add);
            for (int k = first; k < plan.i_add; k++) {
                const ggml_tensor * h = ggml_graph_node(gf, k);
                if (h->op != GGML_OP_CONT && h->op != GGML_OP_MUL) {
                    continue;
                }
                alloc_launches += h->data != nullptr;
                alloc_src += overlap(h, conv->src[0]) || overlap(h, conv->src[1]);
            }
            // the fused launch reads the conv's sources and the residual and writes the ADD's result: over the
            // residual only in place. A lifted result nothing reads any more may lie there (the ADD runs last).
            alloc_add += overlap(add, conv->src[0]) || overlap(add, conv->src[1]) ||
                         (overlap(add, plan.residual) && add->data != plan.residual->data);
            alloc_refuse += ggml_cl_conv_add_lift_refuse(gf, i, plan, overlap, nullptr) != nullptr;
        }
        printf("conv-add-cell rows=%u alloc launches=%d over_src=%d add_over=%d refuse=%d\n", rows, alloc_launches,
               alloc_src, alloc_add, alloc_refuse);
        ggml_gallocr_free(galloc);
        printf("conv-add-cell rows=%u ssm_conv=%d fuse=%d adjacent=%d lifted=%d refuse=%d none=%d bad_lift=%d\n",
               rows, ssm_conv, fuse, adjacent, lifted, refuse, none, bad_lift);
        for (const auto & r : reasons) {
            printf("conv-add-cell rows=%u refuse=%s n=%d\n", rows, r.first.c_str(), r.second);
        }
        for (const auto & l : lifts) {
            printf("conv-add-cell rows=%u lift=%s n=%d\n", rows, l.first.c_str(), l.second);
        }
        fflush(stdout);
        ctxs.push_back(std::move(lctx));
    }
    return 0;
}

// 0293: the dynamic-tap convolution's cell. GGML_OPENCL_DYN_CONV is read by the model's reader site
// (src/models/inkling2.cpp, convolve()) into a function-local static, so ONE process reads ONE text. The model is the
// file's tiny inkling2_loop one at its own geometry: the K and V convolutions of its full-attention layer are
// dynamic-tap sites. Without -b no layer has a device: every layer is the CPU's, whose registry declares no
// GGML_DYN_CONV_CAPABILITY_PROC, so the model keeps the chain and its line says why. With -b <device> the layers are
// that device's (the card's row: the OpenCL backend declares the capability and the graph carries the op). One line
// a row count - the DYN_CONV, SSM_CONV, CONT and MUL nodes, the node count, an FNV-1a 64 signature of the node
// sequence's op names - then every line of the run that names the op or the switch. This mode has no parse of its
// own, no getenv and no setenv; the context is the switch cell's.
static int test_dyn_conv_cell(const size_t seed, const float stdev, const char * target_backend) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_INKLING2_LOOP, true);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };   // none: every layer stays the CPU's
    if (target_backend != nullptr) {
        devs[0] = ggml_backend_dev_by_name(target_backend);
        if (devs[0] == nullptr) {
            LOG_ERR("%s: no device named %s\n", __func__, target_backend);
            return 1;
        }
    }
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 4u, 16u }) {
        g_switch_cell_log.clear();

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_ubatch_reserve = 1;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }

        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int dyn_conv = 0, ssm_conv = 0, cont = 0, mul = 0;
        uint64_t sig = 14695981039346656037ull;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            dyn_conv += node->op == GGML_OP_DYN_CONV ? 1 : 0;
            ssm_conv += node->op == GGML_OP_SSM_CONV ? 1 : 0;
            cont     += node->op == GGML_OP_CONT     ? 1 : 0;
            mul      += node->op == GGML_OP_MUL      ? 1 : 0;
            for (const char * p = ggml_op_desc(node); *p != '\0'; ++p) {
                sig ^= (unsigned char) *p;
                sig *= 1099511628211ull;
            }
            sig ^= (unsigned char) ';';
            sig *= 1099511628211ull;
        }
        printf("dyn-conv-cell rows=%u dyn_conv=%d ssm_conv=%d cont=%d mul=%d nodes=%d sig=%016llx\n",
               rows, dyn_conv, ssm_conv, cont, mul, n_nodes, (unsigned long long) sig);
        fflush(stdout);
        ctxs.push_back(std::move(lctx));
    }

    g_switch_cell_log.flush();
    std::vector<std::string> lines;
    for (const std::string & line : g_switch_cell_log.all) {
        if (line.find("op=DYN_CONV") != std::string::npos || line.find("GGML_OPENCL_DYN_CONV=") != std::string::npos) {
            lines.push_back(line);
        }
    }
    printf("dyn-conv-cell lines=%zu\n", lines.size());
    for (const std::string & line : lines) {
        printf("dyn-conv-cell line: %s\n", line.c_str());
    }
    fflush(stdout);
    return 0;
}

// The FA port's sources on the model path. The port's switch and the layer guard are read by the
// model's reader sites (src/models/inkling2.cpp) into function-local statics, so ONE process reads
// ONE text: the runner sets GGML_OPENCL_FA_PORT and, for the guard-0 form, GGML_OPENCL_FA_PORT_RED=5.
// This mode has no parse of its own, no getenv and no setenv; it prints what the reserved graph
// holds. The model is the file's tiny inkling2_loop one, with no device (every layer is the CPU's,
// whose registry declares no "ggml_backend_flash_attn_port_sources", so the guarded form attaches
// nothing), a context with flash attention enabled and n_ubatch 64. The port's graph is a prompt
// batch's only: rows > 8 attach the sources, 1 and 2 rows keep today's graph whatever the switches
// say. The guard-0 form attaches the sources on a CPU layer too; the CPU's supports_op answers yes
// for the src 6/7 indexed bias and does not read the port's sources, so fa_port_settle keeps them.
// The guarded form has no source at all and the op takes today's table.
// The device-free asserts are on the slot assignment: the RED form has port_src == flash_nodes at
// rows 9 and 16 (every attention node attached) and port_src 0 at rows 1 and 2, and the tree before
// the slot assignment aborts the rows-9 reserve; the guarded form has port_src 0 at every row.
// The dense fallback is not a device-free assertion - it needs a layer backend whose supports_op
// declines the port op. This cell keeps every layer on the CPU (model_params.devices =
// {nullptr}), so -b adds nothing and no device can produce a fallback node here: the CPU's
// supports_op keeps the port's sources. That decision (fa_port_settle) is pinned device-free in
// test-backend-ops' mock-registry cases. The RED form:
//   GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_RED=5 build/bin/test-llama-archs -s 1 --fa-port-cell
// prints port_src 4 at rows 9 and 16, 0 at rows 1 and 2, and dense_fallback 0 everywhere.
// One line a row count: the FLASH_ATTN nodes carrying the port's per-query sinks (src[18]), the
// dense fallback nodes (kq_mask_rel_pos), all FLASH_ATTN nodes, the FLASH_ATTN nodes whose indexed
// bias is upstream's (bias_slots), and the node count. The context is kept alive to the end of the
// mode, as the switch cell's is.
// bias_slots is asserted, in both forms and at every row count: every flash attention node of the
// model carries its bias as ggml_flash_attn_ext_set_bias puts it - the table F32 at src[6] with the
// bins on dim 0 and the heads on dim 1 ([n_bins, n_head, rows]), the bins I32 at src[7], one per
// (key, row) - and no other source holds a table. A port op that kept its table elsewhere (the form
// before, at src 12/13 with an op-param flag), or a head-major table, fails it.
static int test_fa_port_cell(const size_t seed, const float stdev) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_INKLING2_LOOP, true);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[1] = { nullptr };   // no device: every layer stays the CPU's
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 2u, 9u, 16u }) {
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_ubatch_reserve = 1;   // the construction reserves stay one row
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }

        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int port_src = 0, dense_fallback = 0, flash_nodes = 0, bias_slots = 0;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                flash_nodes++;
                port_src += node->src[18] != nullptr ? 1 : 0;   // the port's per-query sinks
                const ggml_tensor * q  = node->src[0];
                const ggml_tensor * m  = node->src[3];
                const ggml_tensor * bt = node->src[6];
                const ggml_tensor * bi = node->src[7];
                bool other_table = false;   // an F32 3-D source past the sinks other than the table
                for (int s = 8; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * x = node->src[s];
                    other_table = other_table || (x != nullptr && x->type == GGML_TYPE_F32 && x->ne[2] > 1 && s != 18);
                }
                bias_slots += bt != nullptr && bi != nullptr && m != nullptr &&
                    bt->type == GGML_TYPE_F32 && bi->type == GGML_TYPE_I32 &&
                    bt->ne[1] == q->ne[2] && bt->ne[2] == q->ne[1]*q->ne[3] &&
                    bi->ne[0] == m->ne[0] && bi->ne[1] == bt->ne[2] && !other_table ? 1 : 0;
            }
            dense_fallback += strcmp(node->name, "kq_mask_rel_pos") == 0 ? 1 : 0;
        }
        printf("fa-port-cell rows=%u port_src=%d dense_fallback=%d flash_nodes=%d bias_slots=%d nodes=%d\n",
               rows, port_src, dense_fallback, flash_nodes, bias_slots, n_nodes);
        fflush(stdout);
        if (flash_nodes == 0 || bias_slots != flash_nodes) {
            LOG_ERR("%s: %d of %d flash attention nodes carry the indexed bias as set_bias puts it\n",
                    __func__, bias_slots, flash_nodes);
            return 1;
        }
        ctxs.push_back(std::move(lctx));   // its graph must stay allocated
    }
    return 0;
}

// lead 1b: the residual-stack writes. The model copies a block's state [n_embd, n_tokens] into one row of
// the stack's [n_embd, n_slot + 1, n_tokens] store - a strided view whose rows are n_embd floats at the
// stack's row stride, so the copy dispatch's rows kernel is the one that fits it: the dispatch asks the
// pure route function in ggml-opencl-cpy-route.h, GGML_CL_CPY_ROUTE_ROWS wants the two sides' four
// dimensions equal, dim 0 contiguous on both, and dim 0 at least 256 long. A source left
// two-dimensional against the three-dimensional destination fails the shape term, so the copy takes the
// generic per-element kernel: on Xe four 64-bit div/mod an element, the decode's largest per-launch
// cost. One line a row count: how many copies write a stack row, how many the route function sends to
// the rows kernel (it is the dispatch's own predicate, not a copy of it), and the nodes. CPU only.
static int test_res_copy_cell(const size_t seed, const float stdev) {
    // the rows kernel wants dim 0 at least 256 long; the tiny fixture's default is 128, so the model is
    // asked for 256 (the switch cell's geometry): the assertion is the product's condition, not the fixture's
    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_INKLING2_LOOP, true, 256, GGML_LOOP_CONTROL_RANK);

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[1] = { nullptr };   // no device: every layer stays the CPU's
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    int failed = 0;
    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 2u, 9u, 16u }) {
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_ubatch_reserve = 1;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }

        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int res_copies = 0, rows_ok = 0;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_CPY) {
                continue;
            }
            const ggml_tensor * s0 = node->src[0];
            const ggml_tensor * s1 = node->src[1];
            // the destination is one row of a stack: dim 1 is a single row, dim 0 is contiguous, and
            // the row stride repeats over the stack's rows above it (so the view is not contiguous)
            if (s1->ne[1] != 1 || s1->ne[2] < 2 || s1->nb[1] != (size_t) s1->ne[0] * sizeof(float) ||
                s1->nb[2] == s1->nb[1] || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
                ggml_nelements(s0) != ggml_nelements(s1)) {
                continue;
            }
            res_copies++;
            // the dispatch's own kernel choice, fed the node's real shapes and strides
            struct ggml_cl_cpy_route_args rt;
            memset(&rt, 0, sizeof(rt));
            rt.ts0 = (int) s0->type;
            rt.ts1 = (int) s1->type;
            rt.ne0 = s0->ne; rt.nb0 = s0->nb;
            rt.nelem0 = (uint64_t) ggml_nelements(s0);
            rt.ne1 = s1->ne; rt.nb1 = s1->nb;
            rt.nelem1 = (uint64_t) ggml_nelements(s1);
            rt.flat_on = 1; rt.t01_on = 1;
            rt.has_flat = 1; rt.has_rows = 1; rt.has_pack = 1; rt.has_t01 = 1;
            if (ggml_cl_cpy_route(&rt) == GGML_CL_CPY_ROUTE_ROWS) {
                rows_ok++;
            }
        }
        printf("res-copy-cell rows=%u res_copies=%d rows_ok=%d nodes=%d\n",
               rows, res_copies, rows_ok, n_nodes);
        fflush(stdout);
        // one row is the first token: the chain's stack writes only start above the first, so that row
        // count asserts the absence of copies, a wider batch asserts that each one is a rows copy
        if ((rows > 1 && res_copies == 0) || rows_ok != res_copies) {
            failed = 1;
        }
        ctxs.push_back(std::move(lctx));   // its graph must stay allocated
    }
    return failed;
}

// the merged q/k/v band views, on the product's own graph. On the card the fused arm cuts
// the merged [n_embd, n_tokens] destination into 2-D bands and the graph's tail reshapes them to
// 3-D; a band's row stride is the merged tensor's, not the band's, so ggml refuses the reshape
// (ggml_reshape_3d's contiguity assert). The arm's gate asks the layer backend's registry for its
// capability (ggml-opencl/qkv_fuse_gate.h), which no device of this host declares, so this cell
// answers that one name for the CPU device's registry and leaves every other answer to the CPU's
// own: the graph is the CPU's, the arm is the card's. The fixture sets attention.clamp_kqv 1.0 for
// every arch, which refuses the arm by itself; the product's gpt-oss file carries no such key (its
// clamp is 0), so the cell clears it. One line a row count: the merged op's nodes and the shape and
// stride of every band view of it. Then the arm's logits against the chain's, flash attention off
// and on - the ROPE and the attention kernels of the CPU read the views' strides. The arm is a
// decode step's shape (one column), so rows 2 and 20 must build no fused node at all, and the
// numbers are taken one token a call.
static int g_qkv_arm_declares = 1;

static void * qkv_arm_reg_proc(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, GGML_QKV_FUSE_CAPABILITY_PROC) == 0) {
        return (void *) &g_qkv_arm_declares;
    }
    (void) reg;
    return nullptr;   // the CPU's registry answers no other name
}

// the card's declaration, device-free: the CPU device answers the merged matvec's capability name
struct qkv_arm_reg_scope {
    struct ggml_backend_reg     reg = {};
    struct ggml_backend_device * dev = nullptr;
    ggml_backend_reg_t           saved = nullptr;

    qkv_arm_reg_scope() {
        dev = (struct ggml_backend_device *) ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        GGML_ASSERT(dev != nullptr);
        saved = dev->reg;
        reg = *saved;                        // the CPU's own registry, one answer replaced
        reg.iface.get_proc_address = qkv_arm_reg_proc;
        dev->reg = &reg;
    }

    ~qkv_arm_reg_scope() {
        dev->reg = saved;
    }
};

static int test_qkv_arm_cell(const size_t seed, const float stdev) {
    if (!ggml_qkv_fuse_knob_on()) {
        printf("FAIL: qkv-arm-cell: the knob is off (GGML_OPENCL_FUSE_QKV_MUL)\n");
        return 1;
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_OPENAI_MOE, true);
    {
        kv_writer ms(LLM_ARCH_OPENAI_MOE, gguf_ctx.get());
        ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV, 0.0f);
    }

    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[1] = { nullptr };   // no device: every layer stays the CPU's
    model_params.devices = devs;

    tensor_data_params tensor_params = { seed, stdev, false };
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
    if (!model) {
        LOG_ERR("%s: failed to create the gpt-oss model\n", __func__);
        return 1;
    }

    int failed = 0;

    // the graph itself: one reservation a row count, the arm on
    {
        qkv_arm_reg_scope scope;
        std::vector<llama_context_ptr> ctxs;
        for (const uint32_t rows : { 1u, 2u, 20u }) {
            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx            = 0;
            ctx_params.n_threads        = 4;
            ctx_params.n_threads_batch  = 4;
            ctx_params.n_ubatch         = 64;
            ctx_params.n_ubatch_reserve = 1;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
                return 1;
            }
            ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
            if (!gf) {
                LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
                return 1;
            }
            int fused_qkv = 0, bands = 0;
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; i++) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                if (node->op == GGML_OP_QKV_FUSE) {
                    fused_qkv++;
                    continue;
                }
                if (node->op != GGML_OP_VIEW || node->src[0] == nullptr || node->src[0]->op != GGML_OP_QKV_FUSE) {
                    continue;
                }
                bands++;
                printf("qkv-arm-cell rows=%u band ne=[%" PRId64 ",%" PRId64 ",%" PRId64 "] nb=[%zu,%zu,%zu] cont=%d\n",
                       rows, node->ne[0], node->ne[1], node->ne[2],
                       node->nb[0], node->nb[1], node->nb[2], ggml_is_contiguous(node) ? 1 : 0);
            }
            printf("qkv-arm-cell rows=%u qkv_fuse=%d bands=%d nodes=%d\n", rows, fused_qkv, bands, n_nodes);
            fflush(stdout);
            // one column is the arm's shape: above it the graph keeps the three matvecs
            if (rows == 1 && (fused_qkv == 0 || bands != 3*fused_qkv)) {
                printf("FAIL: qkv-arm-cell rows=1: the merged arm did not build its three bands\n");
                failed = 1;
            }
            if (rows != 1 && (fused_qkv != 0 || bands != 0)) {
                printf("FAIL: qkv-arm-cell rows=%u: the merged arm is a decode step's shape, %d nodes at %u rows\n",
                       rows, fused_qkv, rows);
                failed = 1;
            }
            ctxs.push_back(std::move(lctx));   // its graph must stay allocated
        }
    }

    // the numbers: the arm's graph against the chain's, flash attention off and on
    std::vector<llama_token> tokens;
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (uint32_t i = 0; i < 20; i++) {
        tokens.push_back((llama_token) (1 + i % (n_vocab - 1)));
    }
    auto logits_of = [&](const bool arm, const bool fa, const char * what) {
        std::unique_ptr<qkv_arm_reg_scope> scope;
        if (arm) {
            scope = std::make_unique<qkv_arm_reg_scope>();
        }
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx            = 0;
        ctx_params.n_threads        = 4;
        ctx_params.n_threads_batch  = 4;
        ctx_params.n_ubatch         = 64;
        ctx_params.n_ubatch_reserve = 1;
        ctx_params.flash_attn_type  = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            throw std::runtime_error(std::string("failed to create the ") + what + " context");
        }
        // one token a call: a single token is the arm's shape, a longer batch is the chain's
        std::vector<float> ret;
        ret.reserve(tokens.size()*n_vocab);
        GGML_ASSERT(tokens.size() <= llama_n_ctx(lctx.get()));
        for (uint32_t pos = 0; pos < tokens.size(); pos++) {
            common_batch batch(lctx.get());
            batch.add(tokens[pos], pos, 0, true);
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error(std::string("failed to decode a token of the ") + what + " run");
            }
            const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
            for (uint32_t j = 0; j < n_vocab; j++) {
                ret.push_back(logits_ith[j]);
            }
        }
        return ret;
    };
    for (const bool fa : { false, true }) {
        const std::vector<float> chain = logits_of(false, fa, "chain");
        const std::vector<float> arm   = logits_of(true,  fa, "arm");
        const double err = chain.size() == arm.size() ? nmse(chain, arm) : -1.0;
        printf("qkv-arm-cell fa=%d tokens=%zu chain=%zu arm=%zu nmse=%.3e\n",
               fa ? 1 : 0, tokens.size(), chain.size(), arm.size(), err);
        fflush(stdout);
        if (chain.size() != arm.size() || !(err <= 1e-9)) {
            printf("FAIL: qkv-arm-cell fa=%d: the arm's logits differ from the chain's\n", fa ? 1 : 0);
            failed = 1;
        }
    }

    return failed;
}

// 0295: the conv state store's small source (the direct layout, C4). The store (llama-graph.cpp,
// build_conv_state_store) copies, from the conv's input x [n_cols + T, C, S], the last n_cols columns (n_rs_seq 0) or
// K = n_rs_seq + 1 windows of n_cols columns, the last one ending at x's last column (the rollback slots). In the
// direct layout the op does not read x, and the store is handed llm_graph_conv_store_src(): the history and only the
// last m tokens of cur, m = min(T, n_rs_seq + n_cols). This cell builds x as convolve() builds it and the small source
// with the product's function, computes both on the CPU and compares every byte of every window the store reads from
// each, and the source's width. The windows are build_conv_state_store's arithmetic, restated here: a RULE test (the
// store itself needs a recurrent memory context; test-conv-direct's T4-S C3 pins that function's bytes, so a change
// to its arithmetic is seen there). The card runs the store itself: --rs-rollback -b <device>, the switch at direct.
// One line a cell (n_rs_seq 0 and 3, 1..8 and 1024 tokens, one and two sequences), then the count. Red at 0295: the
// source is a stub that returns null.
static int test_conv_store_cell(const size_t seed) {
    const int64_t n_cols = 3, C = 64, C_all = 80, offset = 8;
    std::mt19937 rng((uint32_t) seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    int n_cells = 0, n_bad = 0;
    for (const uint32_t n_rs : { 0u, 3u }) {
        const int64_t K = (int64_t) n_rs + 1;
        for (const int64_t T : { 1, 2, 3, 4, 5, 6, 7, 8, 1024 }) {
            for (const int64_t S : { 1, 2 }) {
                ggml_init_params params = { 64*1024*1024, nullptr, false };
                ggml_context_ptr ctx(ggml_init(params));
                // the history a channel view of a wider state row, as convolve() takes it
                ggml_tensor * rows = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_cols, C_all, S);
                ggml_tensor * cur  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, C, T*S);
                for (ggml_tensor * t : { rows, cur }) {
                    float * d = (float *) t->data;
                    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                        d[i] = u(rng);
                    }
                }
                ggml_tensor * past = ggml_view_3d(ctx.get(), rows, n_cols, C, S, rows->nb[1], rows->nb[2],
                                                  offset*rows->nb[1]);
                // x as convolve() builds it (src/models/inkling2.cpp), the small source as the product builds it
                ggml_tensor * x  = ggml_concat(ctx.get(), past,
                                               ggml_transpose(ctx.get(), ggml_reshape_3d(ctx.get(), cur, C, T, S)), 0);
                ggml_tensor * xs = llm_graph_conv_store_src(ctx.get(), past, cur, T, S, n_rs);
                const int64_t m_want = std::min<int64_t>(T, (int64_t) n_rs + n_cols);
                n_cells++;
                if (xs == nullptr) {
                    printf("conv-store-cell n_rs_seq=%u T=%lld S=%lld m=%lld: FAIL (no source)\n", n_rs, (long long) T,
                           (long long) S, (long long) m_want);
                    n_bad++;
                    continue;
                }
                ggml_cgraph * gf = ggml_new_graph(ctx.get());
                ggml_build_forward_expand(gf, x);
                ggml_build_forward_expand(gf, xs);
                ggml_graph_compute_with_ctx(ctx.get(), gf, 2);
                // the first column of each window the store reads from a source of n + n_cols columns, slot order
                auto windows = [&](const ggml_tensor * src) {
                    std::vector<int64_t> first;
                    const int64_t n = src->ne[0] - n_cols;
                    if (n_rs == 0) {
                        first.push_back(n);
                        return first;
                    }
                    const int64_t Kw = std::min(n, K);
                    for (int64_t w = 0; w < Kw; ++w) {
                        first.push_back(n - (Kw - 1) + w);
                    }
                    return first;
                };
                const std::vector<int64_t> fx = windows(x);
                const std::vector<int64_t> fs = windows(xs);
                int64_t differ = 0;
                if (fx.size() == fs.size()) {
                    for (size_t w = 0; w < fx.size(); ++w) {
                        for (int64_t s = 0; s < S; ++s) {
                            for (int64_t c = 0; c < C; ++c) {
                                for (int64_t j = 0; j < n_cols; ++j) {
                                    const char * a = (const char *) x->data + (fx[w] + j)*x->nb[0] + c*x->nb[1] + s*x->nb[2];
                                    const char * b = (const char *) xs->data + (fs[w] + j)*xs->nb[0] + c*xs->nb[1] + s*xs->nb[2];
                                    differ += std::memcmp(a, b, sizeof(float)) != 0 ? 1 : 0;
                                }
                            }
                        }
                    }
                }
                const bool ok = xs->ne[0] == n_cols + m_want && xs->ne[1] == C && xs->ne[2] == S &&
                                fx.size() == fs.size() && differ == 0;
                printf("conv-store-cell n_rs_seq=%u T=%lld S=%lld m=%lld cols=%lld windows=%zu/%zu differ=%lld: %s\n",
                       n_rs, (long long) T, (long long) S, (long long) m_want, (long long) xs->ne[0], fs.size(),
                       fx.size(), (long long) differ, ok ? "ok" : "FAIL");
                n_bad += ok ? 0 : 1;
            }
        }
    }
    printf("conv-store-cell: %d cells, %d failed\n", n_cells, n_bad);
    fflush(stdout);
    return n_bad == 0 ? 0 : 1;
}
// 0362: the conv state store's lines: every line of the run that names the op or a switch the model reads around it
static void conv_store_cell_lines(const char * tag) {
    g_switch_cell_log.flush();
    std::vector<std::string> lines;
    for (const std::string & line : g_switch_cell_log.all) {
        if (line.find("op=CONV_STORE") != std::string::npos || line.find("op=CONV_STATE_STORE") != std::string::npos ||
            line.find("GGML_OPENCL_CONV_STORE=") != std::string::npos || line.find("op=DYN_CONV") != std::string::npos ||
            line.find("GGML_OPENCL_DYN_CONV=") != std::string::npos) {
            lines.push_back(line);
        }
    }
    printf("%s lines=%zu\n", tag, lines.size());
    for (const std::string & line : lines) {
        printf("%s line: %s\n", tag, line.c_str());
    }
    fflush(stdout);
}

static llama_model_ptr conv_store_cell_model(llm_arch arch, const size_t seed, const float stdev, const char * target_backend) {
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };   // none: every layer stays the CPU's
    if (target_backend != nullptr) {
        devs[0] = ggml_backend_dev_by_name(target_backend);
        if (devs[0] == nullptr) {
            LOG_ERR("%s: no device named %s\n", __func__, target_backend);
            return nullptr;
        }
    }
    model_params.devices = devs;
    tensor_data_params tensor_params = { seed, stdev };
    return llama_model_ptr(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &tensor_params, model_params));
}

// 0362: the conv state store's grouping cell (C5). GGML_OPENCL_CONV_STORE (and GGML_OPENCL_DYN_CONV, which the caller
// may set too) is read by the model's reader sites (src/models/inkling2.cpp) into function-local statics, so ONE
// process reads ONE text. The model is the file's tiny inkling2_loop one (a layer built twice in a graph: the loop's
// core); the context has n_rs_seq 3 (K 4, the served dspark 3), so the op is the layer's store below 6 rows. Without -b
// no layer has a device: the CPU's registry declares no GGML_CONV_STORE_CAPABILITY_PROC, so the model keeps each
// site's store and its line says why; with -b <device> the layers are that device's (the card's row); a build with
// GGML_CONV_STORE_RED 20 drops the guard so the CPU runs the op. One line a row count (1 .. 6 and 64): the
// CONV_STATE_STORE nodes, the SET_ROWS nodes into a recurrent state (cache_r_l*), the ARANGE, CONCAT and CPY nodes,
// the node count and an FNV-1a 64 signature of the node sequence's op names; then every line of the run that names the
// op or a switch it reads. This mode has no parse of its own, no getenv and no setenv.
static int test_conv_store_group_cell(const size_t seed, const float stdev, const char * target_backend) {
    llama_model_ptr model = conv_store_cell_model(LLM_ARCH_INKLING2_LOOP, seed, stdev, target_backend);
    if (!model) {
        LOG_ERR("%s: failed to create the inkling2_loop model\n", __func__);
        return 1;
    }

    std::vector<llama_context_ptr> ctxs;
    for (const uint32_t rows : { 1u, 2u, 3u, 4u, 5u, 6u, 64u }) {
        g_switch_cell_log.clear();

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_ubatch_reserve = 1;
        ctx_params.n_rs_seq        = 3;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            LOG_ERR("%s: failed to create the context of %u rows\n", __func__, rows);
            return 1;
        }

        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), rows, 1, rows);
        if (!gf) {
            LOG_ERR("%s: failed to reserve the graph of %u rows\n", __func__, rows);
            return 1;
        }
        int store = 0, set_rows_r = 0, arange = 0, concat = 0, cpy = 0;
        uint64_t sig = 14695981039346656037ull;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            store  += node->op == GGML_OP_CONV_STATE_STORE ? 1 : 0;
            arange += node->op == GGML_OP_ARANGE ? 1 : 0;
            concat += node->op == GGML_OP_CONCAT ? 1 : 0;
            cpy    += node->op == GGML_OP_CPY ? 1 : 0;
            if (node->op == GGML_OP_SET_ROWS && node->view_src != nullptr &&
                std::strncmp(node->view_src->name, "cache_r_l", 9) == 0) {
                set_rows_r++;
            }
            for (const char * p = ggml_op_desc(node); *p != '\0'; ++p) {
                sig ^= (unsigned char) *p;
                sig *= 1099511628211ull;
            }
            sig ^= (unsigned char) ';';
            sig *= 1099511628211ull;
        }
        printf("conv-store-group-cell rows=%u store=%d set_rows_r=%d arange=%d concat=%d cpy=%d nodes=%d sig=%016llx\n",
               rows, store, set_rows_r, arange, concat, cpy, n_nodes, (unsigned long long) sig);
        fflush(stdout);
        ctxs.push_back(std::move(lctx));
    }

    conv_store_cell_lines("conv-store-group-cell");
    return 0;
}

// every layer's recurrent conv state of a context (llama_memory_recurrent's r_l: all planes of all cells)
static std::vector<ggml_tensor *> conv_store_cell_states(llama_context * lctx) {
    llama_memory_t mem = llama_get_memory(lctx);
    llama_memory_recurrent * recr = nullptr;
    if (auto * h = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        recr = h->get_mem_recr();
    } else if (auto * h2 = dynamic_cast<llama_memory_hybrid *>(mem)) {
        recr = h2->get_mem_recr();
    } else {
        recr = dynamic_cast<llama_memory_recurrent *>(mem);
    }
    std::vector<ggml_tensor *> ret;
    if (recr != nullptr) {
        for (ggml_tensor * t : recr->r_l) {
            if (t != nullptr) {
                ret.push_back(t);
            }
        }
    }
    return ret;
}

// 0362: the conv state store's bytes cell (C5): the op against build_conv_state_store from the same inputs, on the
// model's real path. ONE process reads ONE text of GGML_OPENCL_CONV_STORE (and GGML_OPENCL_DYN_CONV); the caller
// compares each cell's hash under a text with the cell's hash under the unset text (the store as today). A cell: both
// Inkling archs, n_rs_seq 0, 3 and 7, T 1 .. n_rs_seq + 2 (every row count below the boundary n_rs_seq + 3), one and two
// sequences, a prefix of 1 or of 12 tokens a sequence. A fresh context; every word of every layer's recurrent state
// (every plane of every cell) set to a sentinel of its plane, 0x7f7f0000 + plane (a finite float, one per plane);
// the prefix decoded, then one batch of T tokens a sequence; then the FNV-1a 64 of every byte of every layer's state,
// in layer order, and the CONV_STATE_STORE nodes of the graph of that batch. After a 1-token prefix the planes from 1
// on hold their sentinel until the batch, so a plane the store must leave unwritten is checked unwritten; after a
// 12-token prefix (the store as a prompt chunk writes it) every plane holds that prefix's windows. One line a cell,
// then every line of the run that names the op or a switch it reads. No parse of its own, no getenv, no setenv.
static int test_conv_store_bytes_cell(const size_t seed, const float stdev, const char * target_backend) {
    const uint32_t n_vocab = 128;
    int n_cells = 0;
    for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
        llama_model_ptr model = conv_store_cell_model(arch, seed, stdev, target_backend);
        if (!model) {
            LOG_ERR("%s: failed to create the %s model\n", __func__, llm_arch_name(arch));
            return 1;
        }
        const std::vector<llama_token> toks[2] = { get_tokens(64, n_vocab, seed), get_tokens(64, n_vocab, seed + 1) };
        for (const uint32_t n_rs : { 0u, 3u, 7u }) {
            for (uint32_t T = 1; T <= n_rs + 2; ++T) {
                for (const uint32_t S : { 1u, 2u }) {
                    for (const uint32_t P : { 1u, 12u }) {
                        llama_context_params ctx_params = llama_context_default_params();
                        ctx_params.n_ctx           = 0;
                        ctx_params.n_threads       = 4;
                        ctx_params.n_threads_batch = 4;
                        ctx_params.n_ubatch        = 64;
                        ctx_params.n_seq_max       = S;
                        ctx_params.n_rs_seq        = n_rs;
                        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
                        if (!lctx) {
                            LOG_ERR("%s: failed to create a context\n", __func__);
                            return 1;
                        }
                        const std::vector<ggml_tensor *> states = conv_store_cell_states(lctx.get());
                        if (states.empty()) {
                            LOG_ERR("%s: the context has no recurrent state\n", __func__);
                            return 1;
                        }
                        for (ggml_tensor * t : states) {
                            const int64_t planes = n_rs + 1;
                            const int64_t cells  = t->ne[1]/planes;
                            std::vector<uint32_t> words((size_t) ggml_nelements(t));
                            for (int64_t r = 0; r < t->ne[1]; ++r) {
                                for (int64_t e = 0; e < t->ne[0]; ++e) {
                                    words[(size_t) (r*t->ne[0] + e)] = 0x7f7f0000u + (uint32_t) (r/cells);
                                }
                            }
                            ggml_backend_tensor_set(t, words.data(), 0, words.size()*sizeof(uint32_t));
                        }
                        // the tokens [beg, beg + n) of each sequence's stream as one batch, the last one's logits out
                        auto decode = [&](uint32_t beg, uint32_t n) {
                            common_batch batch(lctx.get());
                            for (uint32_t s = 0; s < S; ++s) {
                                for (uint32_t pos = beg; pos < beg + n; ++pos) {
                                    batch.add(toks[s][pos], pos, s, pos + 1 == beg + n);
                                }
                            }
                            return llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
                        };
                        if (!decode(0, P) || !decode(P, T)) {
                            LOG_ERR("%s: failed to decode\n", __func__);
                            return 1;
                        }
                        uint64_t h = 14695981039346656037ull;
                        for (ggml_tensor * t : states) {
                            std::vector<unsigned char> bytes(ggml_nbytes(t));
                            ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
                            for (unsigned char c : bytes) {
                                h ^= c;
                                h *= 1099511628211ull;
                            }
                        }
                        ggml_cgraph * gf = llama_graph_reserve(lctx.get(), T*S, S, T*S);
                        int ops = 0;
                        if (gf != nullptr) {
                            for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                                ops += ggml_graph_node(gf, i)->op == GGML_OP_CONV_STATE_STORE ? 1 : 0;
                            }
                        }
                        printf("conv-store-bytes arch=%s n_rs_seq=%u prefix=%u T=%u S=%u ops=%d hash=%016llx\n",
                               llm_arch_name(arch), n_rs, P, T, S, gf != nullptr ? ops : -1, (unsigned long long) h);
                        fflush(stdout);
                        n_cells++;
                    }
                }
            }
        }
    }
    printf("conv-store-bytes cells=%d\n", n_cells);
    conv_store_cell_lines("conv-store-bytes");
    return 0;
}

static const double RS_ROLLBACK_NMSE_MAX = 1e-6;

// the bound that guards the widened conv windows of build_conv_state_store (llama-graph.cpp):
// Kw overlapping windows of n_cols columns, the last one ending at the source's last column, are inside;
// one window more reaches one element past the source and must be refused
static bool test_view_bound() {
    bool ok = true;
    const int64_t n_cols = 3, channels = 5, n_seqs = 1;
    for (int64_t n = 1; n <= 16; n++) {
        for (int64_t Kw = 1; Kw <= std::min<int64_t>(n, 9); Kw++) {
            ggml_init_params params = { 16*1024*1024, nullptr, false };
            ggml_context_ptr ctx(ggml_init(params));
            ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n + n_cols, channels, n_seqs);
            ggml_tensor * w = ggml_view_4d(ctx.get(), x, n_cols, 1, channels, n_seqs,
                    ggml_element_size(x), x->nb[1], x->nb[2], ggml_row_size(x->type, n - (Kw - 1)));
            w->ne[1] = Kw;
            const bool in  = llm_graph_view_in_source(w);
            w->ne[1] = Kw + 1;
            const bool out = !llm_graph_view_in_source(w);
            if (!in || !out) {
                LOG("%s: n=%d Kw=%d: %s\n", __func__, (int) n, (int) Kw, !in ? "FAIL (a valid view refused)" : "FAIL (a view one window too wide accepted)");
                ok = false;
            }
        }
    }
    // an offset near SIZE_MAX must not wrap into bounds
    {
        ggml_init_params params = { 1024*1024, nullptr, false };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
        ggml_tensor * w = ggml_view_1d(ctx.get(), x, 4, 0);
        w->view_offs = SIZE_MAX - 8;
        if (llm_graph_view_in_source(w)) {
            LOG("%s: FAIL (a wrapping offset accepted)\n", __func__);
            ok = false;
        }
    }
    LOG("%s: %s\n", __func__, ok ? "passed" : "FAILED");
    return ok;
}

// recurrent-state rollback (n_rs_seq), on the CPU. A cell: after a prefix, a batch of n_batch tokens per
// sequence; the last n_drop of sequence 0 are wrong and are removed with llama_memory_seq_rm(), then every
// sequence gets its next right token. The logits of each must be the ones of a context without snapshot
// planes that never saw a wrong token. This is what a speculative verify step does to the target.
// A rollback of d tokens reads snapshot slot d, so the sweep over n_drop reads every slot back.
// With two sequences the second one is not rolled back and must keep its state.
struct rs_rollback_fixture {
    llama_model * model;
    uint32_t      n_vocab;
    std::vector<llama_token> tokens[2]; // one stream per sequence

    static constexpr uint32_t n_prefix = 24;

    // reference logits of the token at position pos of a stream, after its right tokens [0, pos)
    std::map<std::pair<int, uint32_t>, std::vector<float>> refs;

    llama_context_ptr make_ctx(uint32_t n_rs, uint32_t n_seq) const {
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_seq_max       = n_seq;
        ctx_params.n_rs_seq        = n_rs;
        llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
        if (!lctx) {
            throw std::runtime_error("failed to create llama context");
        }
        return lctx;
    }

    // one batch: for each sequence the tokens [beg[s], end[s]) of stream[s], the last n_wrong of sequence 0 replaced
    // returns the logits of the first row of each sequence
    std::vector<std::vector<float>> decode(llama_context * lctx, const int * stream, uint32_t n_seq,
            const uint32_t * beg, const uint32_t * end, uint32_t n_wrong) const {
        common_batch batch(lctx);
        std::vector<int32_t> first;
        for (uint32_t s = 0; s < n_seq; s++) {
            first.push_back(batch.size());
            for (uint32_t pos = beg[s]; pos < end[s]; pos++) {
                const llama_token tok   = tokens[stream[s]][pos];
                const bool        wrong = s == 0 && pos >= end[s] - n_wrong;
                batch.add(wrong ? (tok + 1) % n_vocab : tok, pos, s, true);
            }
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
        std::vector<std::vector<float>> ret;
        for (uint32_t s = 0; s < n_seq; s++) {
            const float * logits = llama_get_logits_ith(lctx, first[s]);
            ret.emplace_back(logits, logits + n_vocab);
        }
        return ret;
    }

    const std::vector<float> & ref(int stream, uint32_t pos) {
        const auto key = std::make_pair(stream, pos);
        auto it = refs.find(key);
        if (it != refs.end()) {
            return it->second;
        }
        // the prefix as one batch, then one token at a time, in a context without snapshot planes
        llama_context_ptr lctx = make_ctx(0, 1);
        const uint32_t b0 = 0, e0 = n_prefix;
        decode(lctx.get(), &stream, 1, &b0, &e0, 0);
        for (uint32_t p = n_prefix; p <= pos; p++) {
            const uint32_t b = p, e = p + 1;
            auto logits = decode(lctx.get(), &stream, 1, &b, &e, 0);
            refs[std::make_pair(stream, p)] = std::move(logits[0]);
        }
        return refs.at(key);
    }

    // returns 0 = ok, 1 = wrong logits, 2 = the removal was refused; err = the worst NMSE of the cell
    int cell(uint32_t n_rs_seq, uint32_t n_batch, uint32_t n_drop, uint32_t n_seq, double & err) {
        GGML_ASSERT(n_drop <= n_rs_seq && n_drop < n_batch && n_seq >= 1 && n_seq <= 2);
        GGML_ASSERT(n_prefix + n_batch + 1 <= tokens[0].size());

        const int      stream[2] = { 0, 1 };
        const uint32_t n_all     = n_prefix + n_batch;
        const uint32_t n_keep    = n_all - n_drop; // the tokens of sequence 0 that stay

        llama_context_ptr lctx = make_ctx(n_rs_seq, n_seq);
        if (llama_n_rs_seq(lctx.get()) != n_rs_seq) {
            throw std::runtime_error("the context did not take n_rs_seq");
        }
        {
            const uint32_t beg[2] = { 0, 0 }, end[2] = { n_prefix, n_prefix };
            decode(lctx.get(), stream, n_seq, beg, end, 0);
        }
        {
            const uint32_t beg[2] = { n_prefix, n_prefix }, end[2] = { n_all, n_all };
            decode(lctx.get(), stream, n_seq, beg, end, n_drop);
        }
        if (n_drop > 0 && !llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_keep, -1)) {
            return 2;
        }
        const uint32_t beg[2] = { n_keep, n_all }, end[2] = { n_keep + 1, n_all + 1 };
        const auto got = decode(lctx.get(), stream, n_seq, beg, end, 0);

        // the bound: the kept tokens are decoded one at a time in the reference and as one batch here, so the
        // two differ by float summation order only (1e-8 class on these models); a state that kept a wrong
        // token's conv input, or a snapshot read from the wrong slot, is off by 1e-4 and more
        err = 0.0;
        for (uint32_t s = 0; s < n_seq; s++) {
            err = std::max(err, nmse(ref(stream[s], beg[s]), got[s]));
        }
        return err > RS_ROLLBACK_NMSE_MAX ? 1 : 0;
    }
};

// cell_rs / cell_batch > 0: only the cells of that n_rs_seq and batch size (a failing cell can abort the
// process, so a caller can walk the cells one process each)
static int test_rs_rollback(const std::string & arch_filter, const size_t seed, const float stdev, const uint32_t cell_rs, const uint32_t cell_batch,
        const char * target_backend) {
    const uint32_t n_vocab = 128;

    bool all_ok = cell_rs > 0 || test_view_bound();
    size_t n_cells = 0, n_rollback = 0, n_failed = 0, n_refused = 0;
    double worst = 0.0;
    std::string worst_cell = "none";
    // slots_read[d]: cells that rolled back d tokens, i.e. read snapshot slot d
    std::vector<size_t> slots_read(9, 0);

    for (const llm_arch & arch : llm_arch_all()) {
        if (arch != LLM_ARCH_INKLING2 && arch != LLM_ARCH_INKLING2_LOOP) {
            continue; // the archs whose conv state store is checked here
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        // 0295: -b puts the layers on that device (the card's run of the conv state store); the CPU otherwise
        ggml_backend_dev_t dev = target_backend != nullptr ? ggml_backend_dev_by_name(target_backend)
                                                           : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { dev });
        model_and_ctx.second.reset();

        rs_rollback_fixture fx;
        fx.model     = model_and_ctx.first.get();
        fx.n_vocab   = n_vocab;
        fx.tokens[0] = get_tokens(64, n_vocab, seed);
        fx.tokens[1] = get_tokens(64, n_vocab, seed + 1);

        for (uint32_t n_seq = 1; n_seq <= 2; n_seq++) {
            for (uint32_t n_rs = 1; n_rs <= 8; n_rs++) {
                if (cell_rs > 0 && cell_rs != n_rs) {
                    continue;
                }
                for (uint32_t n_batch = 1; n_batch <= 16; n_batch++) {
                    if (cell_batch > 0 && cell_batch != n_batch) {
                        continue;
                    }
                    // every rollback the batch allows: 0 (nothing removed) up to the plane count
                    for (uint32_t n_drop = 0; n_drop <= std::min(n_rs, n_batch - 1); n_drop++) {
                        double err = 0.0;
                        const int rc = fx.cell(n_rs, n_batch, n_drop, n_seq, err);
                        // 74e7f44 (upstream's llama_memory_recurrent::seq_rm and its rs_max): a ubatch keeps its
                        // snapshots only when it is verify-sized (n_batch <= n_rs_seq + 1, the speculative verify
                        // step); a rollback after a longer ubatch is refused by design, and the cell must see that
                        const bool by_rule = n_drop > 0 && n_batch > n_rs + 1;
                        const bool cell_ok = by_rule ? rc == 2 : rc == 0;
                        n_refused += by_rule && rc == 2;
                        n_cells++;
                        n_rollback += n_drop > 0;
                        slots_read[n_drop]++;
                        const std::string name = std::string(llm_arch_name(arch)) + " seqs=" + std::to_string(n_seq) + " n_rs_seq=" + std::to_string(n_rs) +
                                " batch=" + std::to_string(n_batch) + " drop=" + std::to_string(n_drop);
                        if (err >= worst) {
                            worst      = err;
                            worst_cell = name;
                        }
                        if (!cell_ok) {
                            n_failed++;
                            if (n_failed <= 16 || cell_rs > 0) {
                                LOG("%s: %s: %s (nmse %.2e)\n", __func__, name.c_str(),
                                        by_rule ? "FAIL (a rollback past a verify-sized ubatch was not refused)"
                                                : rc == 1 ? "FAIL (logits)" : "FAIL (seq_rm refused)", err);
                            }
                        }
                        all_ok = all_ok && cell_ok;
                    }
                }
            }
        }
    }
    std::string slots;
    for (size_t d = 1; d < slots_read.size(); d++) {
        slots += (d > 1 ? " " : "") + std::to_string(slots_read[d]);
    }
    LOG("%s: %zu cell(s), %zu with a rollback (%zu of them refused by the verify-sized rule), %zu failed; cells per rollback depth 1..8: %s\n",
            __func__, n_cells, n_rollback, n_refused, n_failed, slots.c_str());
    LOG("%s: %s; worst nmse %.2e (%s), bound %.0e\n", __func__, all_ok && n_cells > 0 ? "all passed" : "FAILED",
            worst, worst_cell.c_str(), RS_ROLLBACK_NMSE_MAX);
    common_log_flush(common_log_main());
    return all_ok && n_cells > 0 ? 0 : 1;
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        if (arch == LLM_ARCH_DORY) {
            continue; // needs the recurrence fixture; upstream's own Dory test is not carried (README, 0108)
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, 0, 0, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool switch_cell = false;
    bool dyn_conv_cell = false;
    bool conv_add_cell = false;
    bool conv_store_cell = false;
    bool     conv_store_group_cell = false;
    bool     conv_store_bytes_cell = false;
    bool fa_port_cell = false;
    bool res_copy_cell = false;
    bool qkv_arm_cell  = false;
    bool     rs_rollback   = false;
    uint32_t rs_cell_rs    = 0;
    uint32_t rs_cell_batch = 0;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rs-rollback") == 0) {
            rs_rollback = true;
        } else if (strcmp(argv[i], "--rs-cell") == 0) {
            if (i + 2 < argc) {
                rs_rollback   = true;
                rs_cell_rs    = (uint32_t) std::stoul(argv[++i]);
                rs_cell_batch = (uint32_t) std::stoul(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--switch-cell") == 0) {
            switch_cell = true;
        } else if (strcmp(argv[i], "--dyn-conv-cell") == 0) {
            dyn_conv_cell = true;
        } else if (strcmp(argv[i], "--conv-add-cell") == 0) {
            conv_add_cell = true;
        } else if (strcmp(argv[i], "--conv-store-cell") == 0) {
            conv_store_cell = true;
        } else if (strcmp(argv[i], "--conv-store-group-cell") == 0) {
            conv_store_group_cell = true;
        } else if (strcmp(argv[i], "--conv-store-bytes-cell") == 0) {
            conv_store_bytes_cell = true;
        } else if (strcmp(argv[i], "--fa-port-cell") == 0) {
            fa_port_cell = true;
        } else if (strcmp(argv[i], "--res-copy-cell") == 0) {
            res_copy_cell = true;
        } else if (strcmp(argv[i], "--qkv-arm-cell") == 0) {
            qkv_arm_cell = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (switch_cell) {
            static int sc_verbosity;
            sc_verbosity = verbosity;
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                g_switch_cell_log.add(text);
                if (common_log_get_verbosity(level) <= sc_verbosity) {
                    fputs(text, stderr);
                }
            }, nullptr);
            return test_switch_cell(seed, stdev);
        }
        if (conv_add_cell) {
            return test_conv_add_cell(seed, stdev);
        }
        if (dyn_conv_cell) {
            static int dc_verbosity;
            dc_verbosity = verbosity;
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                g_switch_cell_log.add(text);
                if (common_log_get_verbosity(level) <= dc_verbosity) {
                    fputs(text, stderr);
                }
            }, nullptr);
            return test_dyn_conv_cell(seed, stdev, target_backend);
        }
        if (conv_store_cell) {
            return test_conv_store_cell(seed);
        }
        if (conv_store_group_cell || conv_store_bytes_cell) {
            static int cs_verbosity;
            cs_verbosity = verbosity;
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                g_switch_cell_log.add(text);
                if (common_log_get_verbosity(level) <= cs_verbosity) {
                    fputs(text, stderr);
                }
            }, nullptr);
            return conv_store_group_cell ? test_conv_store_group_cell(seed, stdev, target_backend)
                                         : test_conv_store_bytes_cell(seed, stdev, target_backend);
        }
        if (fa_port_cell) {
            return test_fa_port_cell(seed, stdev);
        }
        if (res_copy_cell) {
            return test_res_copy_cell(seed, stdev);
        }
        if (qkv_arm_cell) {
            return test_qkv_arm_cell(seed, stdev);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (rs_rollback) {
            static int rs_verbosity;
            rs_verbosity = verbosity;
            llama_log_set([](ggml_log_level level, const char * text, void *) {
                if (common_log_get_verbosity(level) <= rs_verbosity) {
                    fputs(text, stderr);
                }
            }, nullptr);
            return test_rs_rollback(arch_filter, seed, stdev, rs_cell_rs, rs_cell_batch, target_backend);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
