// arcint qwen4 lane, patch 0350: the qwen4exp dense/MoE per-layer rule, on a synthetic GGUF, device-free.
//
// What the rule is (ported by 0161 into src/models/qwen4exp.cpp::load_arch_hparams):
//   <arch>.mlp_only_layers     (bool array, one entry per block, what conversion/qwen4exp.py 0162 writes
//                               from the HF mlp_only_layers plus the MTP block's mtp_dense)
//                               -> hparams.is_mlp_only_impl[il]
//   <arch>.moe_every_n_layers  (the HF decoder_sparse_step; absent means 1)
//                               -> hparams.moe_every_n_layers
//   a layer runs MoE iff  n_expert > 0 && !is_mlp_only[il] && (il+1) % moe_every_n_layers == 0,
//   otherwise it runs a dense MLP(feed_forward_length[il]); that decision is hparams.is_dense_mlp(il)
//   and load_arch_tensors builds one shape or the other from it. The MTP block is a block like every
//   other, so the rule covers it through the same array.
//
// How the hparams are read here: the same llama_model_loader + llama_model_base::load_hparams path
// that tests/test-llama-archs.cpp walks when it calls llama_model_init_from_user, stopped after the
// hparams. The rule is metadata, so this needs no tensors, no allocation and no device. The GGUF is
// built in memory with gguf_init_empty and arch-resolved key names, the kv_writer pattern of that
// test (see tests/test-llama-archs.cpp, "writes arch-resolved GGUF keys into the fixture context").
//
// Red: GGML_QWEN4_RULE_RED=1 makes the reader ignore both keys, i.e. read the file as if it carried
// neither - the behaviour before 0161. Case (a) must then FAIL, and the binary exits 1; a runner
// counts that run's failure as the red passing. Without the env the hook is inert and every case
// passes.

#include "llama.h"
#include "gguf.h"
#include "ggml.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"       // llm_arch, llm_kv
#include "../src/llama-ext.h"        // llama_arch_kv_name
#include "../src/llama-hparams.h"
#include "../src/llama-model.h"      // llama_model, llama_model_create
#include "../src/llama-model-loader.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

static const llm_arch ARCH = LLM_ARCH_QWEN4EXP;

static int g_checks = 0;
static int g_failed = 0;

static void check(bool ok, const std::string & what) {
    g_checks++;
    if (!ok) {
        g_failed++;
        printf("  FAIL %s\n", what.c_str());
    }
}

// the rule as 0161 states it, spelled out here independently of the loader
static bool rule_says_moe(uint32_t il, uint32_t n_expert, bool is_mlp_only, uint32_t step) {
    return n_expert > 0 && !is_mlp_only && (il + 1) % step == 0;
}

// one synthetic file: the metadata the converter (0162) writes for a qwen4exp checkpoint
struct fixture {
    uint32_t         n_layer_trunk;   // HF num_hidden_layers
    uint32_t         n_layer_nextn;   // MTP blocks
    uint32_t         n_expert;        // 0: the file carries no expert metadata at all (dense checkpoint)
    uint32_t         step;            // 0: the moe_every_n_layers key is absent
    std::vector<int> mlp_only;        // trunk layer ids listed in mlp_only_layers; empty: key absent
    bool             mtp_mlp_only;    // the mtp_dense entry the converter appends for the MTP block
    std::vector<uint32_t> n_ff_arr;   // empty: the scalar 128; non-empty: an array, one entry per block

    uint32_t n_layer_all() const { return n_layer_trunk + n_layer_nextn; }
};

// arch-resolved GGUF key name, the test-side equivalent of llama_model_loader::llm_kv
static std::string key(llm_kv kid) {
    return llama_arch_kv_name(ARCH, kid);
}

static gguf_context_ptr make_gguf(const fixture & f) {
    gguf_context_ptr ctx(gguf_init_empty());
    const uint32_t n_all = f.n_layer_all();

    auto u32 = [&](llm_kv kid, uint32_t v) { gguf_set_val_u32(ctx.get(), key(kid).c_str(), v); };
    auto f32 = [&](llm_kv kid, float    v) { gguf_set_val_f32(ctx.get(), key(kid).c_str(), v); };
    auto str = [&](llm_kv kid, const char * v) { gguf_set_val_str(ctx.get(), key(kid).c_str(), v); };
    // the arrays qwen4exp reads per block are bool arrays, exactly as gguf_writer.add_array emits them
    auto bools = [&](llm_kv kid, const std::vector<int> & v) {
        std::vector<int8_t> d(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            d[i] = v[i] ? 1 : 0;
        }
        gguf_set_arr_data(ctx.get(), key(kid).c_str(), GGUF_TYPE_BOOL, d.data(), d.size());
    };

    str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(ARCH));
    str(LLM_KV_GENERAL_NAME,         "qwen4exp-rule-fixture");
    // the loader needs a tokenizer to build the embedding table; the synthetic
    // file carries none, so it takes the dummy-token path (vocab size from the
    // metadata, no token bytes)
    str(LLM_KV_TOKENIZER_MODEL,      "no_vocab");
    u32(LLM_KV_VOCAB_SIZE,           128);
    u32(LLM_KV_CONTEXT_LENGTH,       128);
    u32(LLM_KV_EMBEDDING_LENGTH,     64);
    u32(LLM_KV_BLOCK_COUNT,          n_all);
    u32(LLM_KV_NEXTN_PREDICT_LAYERS, f.n_layer_nextn);
    if (f.n_ff_arr.empty()) {
        u32(LLM_KV_FEED_FORWARD_LENGTH, 128);
    } else {
        gguf_set_arr_data(ctx.get(), key(LLM_KV_FEED_FORWARD_LENGTH).c_str(),
                          GGUF_TYPE_UINT32, f.n_ff_arr.data(), f.n_ff_arr.size());
    }
    u32(LLM_KV_ATTENTION_HEAD_COUNT, 2);
    u32(LLM_KV_ATTENTION_HEAD_COUNT_KV, 1);
    f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);

    // rope.dimension_sections is required by qwen4exp and read as 4 entries
    {
        std::vector<uint32_t> sections{ 16, 16, 16, 16 };
        gguf_set_arr_data(ctx.get(), key(LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(),
                          GGUF_TYPE_UINT32, sections.data(), sections.size());
    }

    // the GDN state geometry: required keys of the arch, none of them zero
    u32(LLM_KV_SSM_CONV_KERNEL,    4);
    u32(LLM_KV_SSM_INNER_SIZE,     128);
    u32(LLM_KV_SSM_STATE_SIZE,     32);
    u32(LLM_KV_SSM_TIME_STEP_RANK, 2);
    u32(LLM_KV_SSM_GROUP_COUNT,    2);

    // hyper-connections: required, count must be > 1, low_rank must be > 0
    u32(LLM_KV_HYPER_CONNECTION_COUNT,    4);
    u32(LLM_KV_HYPER_CONNECTION_LOW_RANK, 8);

    // the GDN/full-attention schedule, as the converter writes it: one flag per block, the MTP
    // block is a full-attention layer and therefore not recurrent
    {
        std::vector<int> rec;
        for (uint32_t il = 0; il < n_all; ++il) {
            rec.push_back(il < f.n_layer_trunk && (il + 1) % 2 != 0);
        }
        bools(LLM_KV_ATTENTION_RECURRENT_LAYERS, rec);
    }

    // the dense/MoE metadata under test
    if (f.n_expert > 0) {
        u32(LLM_KV_EXPERT_COUNT,      f.n_expert);
        u32(LLM_KV_EXPERT_USED_COUNT, 2);
    }
    if (f.step > 0) {
        u32(LLM_KV_MOE_EVERY_N_LAYERS, f.step);
    }
    if (!f.mlp_only.empty() || f.n_layer_nextn > 0) {
        std::vector<int> mlp_only(n_all, 0);
        for (int il : f.mlp_only) {
            mlp_only[il] = 1;
        }
        for (uint32_t il = f.n_layer_trunk; il < n_all; ++il) {
            mlp_only[il] = f.mtp_mlp_only ? 1 : 0;
        }
        bools(LLM_KV_MLP_ONLY_LAYERS, mlp_only);
    }

    return ctx;
}

struct loaded {
    bool           ok = false;
    std::string    err;
    llama_hparams  hp;
};

// the loader path of the archs test, up to and including load_arch_hparams
static loaded load_hparams(gguf_context * meta) {
    loaded r;
    std::vector<std::string> splits;

    try {
        llama_model_loader ml(meta, /*set_tensor_data*/ nullptr, /*ud*/ nullptr,
                              /*fname*/ std::string(), splits, /*file*/ nullptr,
                              LLAMA_LOAD_MODE_NONE, /*check_tensors*/ false, /*no_alloc*/ true,
                              /*load_mtp*/ true, /*kv_overrides*/ nullptr, /*buft_overrides*/ nullptr);

        std::unique_ptr<llama_model> model(llama_model_create(ml, llama_model_default_params()));
        if (!model) {
            r.err = "llama_model_create returned null";
            return r;
        }
        model->load_hparams(ml);
        r.hp = model->hparams;
        r.ok = true;
    } catch (const std::exception & e) {
        r.err = e.what();
    }

    return r;
}

// the flag set that describes the layers the loader picked
static std::string layer_set(const llama_hparams & hp, uint32_t n_all, bool dense) {
    std::string s;
    for (uint32_t il = 0; il < n_all; ++il) {
        if (hp.is_dense_mlp(il) == (dense ? 1u : 0u)) {
            if (!s.empty()) {
                s += ",";
            }
            s += std::to_string(il);
        }
    }
    return s.empty() ? "-" : s;
}

static void run_case(const char * label, const fixture & f, const std::vector<uint32_t> & must_dense,
                     const std::vector<uint32_t> & must_moe, const std::vector<uint32_t> & must_mlp_only) {
    gguf_context_ptr meta = make_gguf(f);
    const uint32_t   n_all = f.n_layer_all();
    const uint32_t   step  = f.step > 0 ? f.step : 1;   // the absent key means 1

    loaded l = load_hparams(meta.get());

    std::string mlp_only_list;
    for (size_t i = 0; i < f.mlp_only.size(); ++i) {
        if (i) {
            mlp_only_list += ",";
        }
        mlp_only_list += std::to_string(f.mlp_only[i]);
    }
    if (mlp_only_list.empty()) {
        mlp_only_list = "-";
    }

    char head[256];
    snprintf(head, sizeof(head), "%s: trunk=%u mtp=%u experts=%u step=%s mlp_only={%s}",
             label, f.n_layer_trunk, f.n_layer_nextn, f.n_expert,
             (f.step > 0 ? std::to_string(f.step) : std::string("absent")).c_str(),
             mlp_only_list.c_str());

    if (!l.ok) {
        g_checks++;
        g_failed++;
        printf("%s -> load FAILED: %s\n", head, l.err.c_str());
        return;
    }

    const int before = g_failed;

    check(l.hp.n_layer_all == n_all, "hparams.n_layer_all matches the file");
    check(l.hp.moe_every_n_layers == step, "hparams.moe_every_n_layers reads the key (absent means 1)");

    for (uint32_t il : must_mlp_only) {
        check(l.hp.is_mlp_only_impl[il] != 0, "is_mlp_only_impl[" + std::to_string(il) + "] is set");
    }
    for (uint32_t il = 0; il < n_all; ++il) {
        if (std::find(must_mlp_only.begin(), must_mlp_only.end(), il) == must_mlp_only.end()) {
            check(l.hp.is_mlp_only_impl[il] == 0, "is_mlp_only_impl[" + std::to_string(il) + "] is clear");
        }
    }

    for (uint32_t il : must_dense) {
        check(l.hp.is_dense_mlp(il), "layer " + std::to_string(il) + " is a dense MLP");
    }
    for (uint32_t il : must_moe) {
        check(!l.hp.is_dense_mlp(il), "layer " + std::to_string(il) + " is MoE");
    }

    // the whole schedule, against the rule spelled out here: a layer neither in the dense nor in the
    // MoE list would be a gap the named checks above could miss
    for (uint32_t il = 0; il < n_all; ++il) {
        const bool mlp_only = std::find(must_mlp_only.begin(), must_mlp_only.end(), il) != must_mlp_only.end();
        const bool want_moe = rule_says_moe(il, f.n_expert, mlp_only, step);
        check(l.hp.is_dense_mlp(il) != (want_moe ? 1u : 0u),
              "rule holds on layer " + std::to_string(il) + " (want " + (want_moe ? "MoE" : "dense") + ")");
    }

    printf("%s -> dense on %s, MoE on %s: %s\n", head,
           layer_set(l.hp, n_all, true).c_str(), layer_set(l.hp, n_all, false).c_str(),
           g_failed == before ? "ok" : "FAILED");
    fflush(stdout);
}


// ---------------------------------------------------------------------------
// 0351 (patch 0351, device-free): the loader's per-layer tensor shapes. The
// same synthetic GGUF plus load_tensors: a layer the rule calls dense must get
// the dense trio (ffn_gate/up/down, [n_embd, n_ff] x2 and [n_ff, n_embd]), a
// MoE layer the expert trio plus the router (ffn_gate_inp, [n_embd, n_expert]);
// a dense layer carrying no feed_forward_length is refused by the loader's
// throw in the is_dense_mlp branch (src/models/qwen4exp.cpp). Device-free: the
// same no-alloc, no-file loader path as the hparams cases above.
//
// Red: GGML_QWEN4_RULE_RED=1 ignores the rule, so the mlp_only layer reads as
// MoE and the dense-trio checks fail - the same env as the hparams case; the
// failure is the red passing.
// ---------------------------------------------------------------------------
static void run_loader_case(const char * label, const fixture & f) {
    gguf_context_ptr meta = make_gguf(f);

    const int before = g_failed;
    std::vector<std::string> splits;
    bool refused = false;
    std::string err;

    try {
        llama_model_loader ml(meta.get(), /*set_tensor_data*/ nullptr, /*ud*/ nullptr,
                              /*fname*/ std::string(), splits, /*file*/ nullptr,
                              LLAMA_LOAD_MODE_NONE, /*check_tensors*/ false, /*no_alloc*/ true,
                              /*load_mtp*/ true, /*kv_overrides*/ nullptr, /*buft_overrides*/ nullptr);

        std::unique_ptr<llama_model> model(llama_model_create(ml, llama_model_default_params()));
        if (!model) {
            throw std::runtime_error("llama_model_create returned null");
        }
        model->load_hparams(ml);
        model->load_vocab(ml);
        if (!model->load_tensors(ml)) {
            throw std::runtime_error("load_tensors returned false");
        }

        const llama_hparams & hp = model->hparams;
        const uint32_t n_embd = hp.n_embd;

        // layer 3, the mlp_only one: a dense trio, no router, no experts
        const llama_layer & dense = model->layers[3];
        check(dense.ffn_gate != nullptr, "layer 3 has a dense ffn_gate");
        check(dense.ffn_up   != nullptr, "layer 3 has a dense ffn_up");
        check(dense.ffn_down != nullptr, "layer 3 has a dense ffn_down");
        if (dense.ffn_gate && dense.ffn_up && dense.ffn_down) {
            const uint32_t ff = hp.n_ff(3);
            check(dense.ffn_gate->ne[0] == (int64_t) n_embd && dense.ffn_gate->ne[1] == (int64_t) ff,
                  "layer 3 dense ffn_gate is [n_embd, n_ff]");
            check(dense.ffn_up->ne[0] == (int64_t) n_embd && dense.ffn_up->ne[1] == (int64_t) ff,
                  "layer 3 dense ffn_up is [n_embd, n_ff]");
            check(dense.ffn_down->ne[0] == (int64_t) ff && dense.ffn_down->ne[1] == (int64_t) n_embd,
                  "layer 3 dense ffn_down is [n_ff, n_embd]");
        }
        check(dense.ffn_gate_inp == nullptr,      "layer 3 has no MoE router");
        check(dense.ffn_gate_up_exps == nullptr,  "layer 3 has no fused expert gate/up");
        check(dense.ffn_down_exps == nullptr,     "layer 3 has no expert down");

        // layer 1, the MoE one: expert trio plus router
        const llama_layer & moe = model->layers[1];
        const uint32_t n_expert = hp.n_expert;
        const uint32_t nf_exp_raw = hp.n_ff_exp(1);
        const uint32_t nf_exp = nf_exp_raw ? nf_exp_raw : hp.n_ff(0) / hp.n_expert_used(1);
        check(moe.ffn_gate_inp != nullptr, "layer 1 has an expert router (ffn_gate_inp)");
        if (moe.ffn_gate_inp) {
            check(moe.ffn_gate_inp->ne[0] == (int64_t) n_embd &&
                  moe.ffn_gate_inp->ne[1] == (int64_t) n_expert,
                  "layer 1 router is [n_embd, n_expert]");
        }
        if (moe.ffn_gate_up_exps != nullptr) {
            check(moe.ffn_gate_up_exps->ne[0] == (int64_t) n_embd &&
                  moe.ffn_gate_up_exps->ne[1] == (int64_t) (nf_exp * 2) &&
                  moe.ffn_gate_up_exps->ne[2] == (int64_t) n_expert,
                  "layer 1 fused gate/up experts is [n_embd, 2*n_ff_exp, n_expert]");
        } else {
            check(moe.ffn_gate_exps != nullptr && moe.ffn_up_exps != nullptr,
                  "layer 1 has the expert gate and up (fused or separate)");
            if (moe.ffn_gate_exps && moe.ffn_up_exps) {
                check(moe.ffn_gate_exps->ne[0] == (int64_t) n_embd &&
                      moe.ffn_gate_exps->ne[1] == (int64_t) nf_exp &&
                      moe.ffn_gate_exps->ne[2] == (int64_t) n_expert,
                      "layer 1 expert gate is [n_embd, n_ff_exp, n_expert]");
                check(moe.ffn_up_exps->ne[0] == (int64_t) n_embd &&
                      moe.ffn_up_exps->ne[1] == (int64_t) nf_exp &&
                      moe.ffn_up_exps->ne[2] == (int64_t) n_expert,
                      "layer 1 expert up is [n_embd, n_ff_exp, n_expert]");
            }
        }
        check(moe.ffn_down_exps != nullptr, "layer 1 has an expert down");
        if (moe.ffn_down_exps) {
            check(moe.ffn_down_exps->ne[0] == (int64_t) nf_exp &&
                  moe.ffn_down_exps->ne[1] == (int64_t) n_embd &&
                  moe.ffn_down_exps->ne[2] == (int64_t) n_expert,
                  "layer 1 expert down is [n_ff_exp, n_embd, n_expert]");
        }
        check(moe.ffn_gate == nullptr && moe.ffn_up == nullptr && moe.ffn_down == nullptr,
              "layer 1 has no dense trio");
    } catch (const std::exception & e) {
        err = e.what();
        refused = true;
    }

    if (refused) {
        g_failed++;
        g_checks++;
        printf("%s -> load_tensors FAILED: %s\n", label, err.c_str());
    } else {
        printf("%s -> dense trio at layer 3, MoE layer 1: %s\n", label,
               g_failed == before ? "ok" : "FAILED");
    }
    fflush(stdout);
}

static void run_loader_refused(const char * label, const fixture & f) {
    std::vector<std::string> splits;
    std::string err;
    bool refused = false;

    try {
        gguf_context_ptr meta = make_gguf(f);
        llama_model_loader ml(meta.get(), nullptr, nullptr, std::string(), splits, nullptr,
                              LLAMA_LOAD_MODE_NONE, false, true, true, nullptr, nullptr);
        std::unique_ptr<llama_model> model(llama_model_create(ml, llama_model_default_params()));
        if (!model) {
            throw std::runtime_error("llama_model_create returned null");
        }
        model->load_hparams(ml);
        model->load_vocab(ml);
        (void) model->load_tensors(ml);
    } catch (const std::exception & e) {
        err = e.what();
        refused = true;
    }

    if (!refused) {
        check(false, "a dense layer with no feed_forward_length is refused");
        printf("%s -> the loader did NOT refuse the file (no throw)\n", label);
    } else {
        check(std::string(err).find("feed_forward_length") != std::string::npos,
              "the refusal names the dense layer's missing feed_forward_length");
        printf("%s -> refused: %s\n", label, err.c_str());
    }
    fflush(stdout);
}

int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;

    const char * red = getenv("GGML_QWEN4_RULE_RED");
    printf("qwen4-a3b-rule: GGML_QWEN4_RULE_RED=%s\n", red ? red : "unset");
    fflush(stdout);

    llama_backend_init();

    // (a) the rule's file: experts, step 2, block 3 listed as mlp_only. The rule in the code is
    //     (il + 1) % moe_every_n_layers == 0, so MoE falls on the odd 0-based indices: block 1 is
    //     the only MoE layer here, 0 and 2 are dense through the step, and 3 is dense only because
    //     mlp_only_layers lists it - without that flag block 3 would be MoE, so the mlp_only gate
    //     and the step are each tested by a different layer.
    run_case("a keys",
             fixture{ /*trunk*/ 4, /*mtp*/ 0, /*experts*/ 8, /*step*/ 2, /*mlp_only*/ {3}, /*mtp mlp_only*/ false },
             /*dense*/ {0, 2, 3}, /*MoE*/ {1}, /*mlp_only flags*/ {3});

    // (b) the same file without the rule's keys: all-MoE, what a file from before 0161 reads as
    run_case("b no-keys",
             fixture{ 4, 0, 8, /*step*/ 0, /*mlp_only*/ {}, false },
             /*dense*/ {}, /*MoE*/ {0, 1, 2, 3}, /*mlp_only flags*/ {});

    // (c) a dense checkpoint (no expert metadata) whose MTP block the converter marks mlp_only:
    //     every block, the MTP block included, runs a dense MLP
    run_case("c dense-mtp",
             fixture{ 4, 1, /*experts*/ 0, 0, /*mlp_only*/ {}, /*mtp mlp_only*/ true },
             /*dense*/ {0, 1, 2, 3, 4}, /*MoE*/ {}, /*mlp_only flags*/ {4});

    // (d) loader shapes, the same file as (a): layer 3 dense (the mlp_only one)
    //     must get the dense trio, layer 1 (MoE) the expert trio plus router
    run_loader_case("d loader-a",
                    fixture{ /*trunk*/ 4, /*mtp*/ 0, /*experts*/ 8, /*step*/ 2, /*mlp_only*/ {3}, /*mtp mlp_only*/ false });

    // (e) the refused file: layer 3 is mlp_only (dense) but the array carries no
    //     feed_forward_length for it - the loader must throw
    run_loader_refused("e loader-refused",
                       fixture{ /*trunk*/ 4, /*mtp*/ 0, /*experts*/ 8, /*step*/ 2, /*mlp_only*/ {3}, /*mtp mlp_only*/ false,
                                /*n_ff_arr*/ {128, 128, 128, 0} });

    llama_backend_free();

    printf("qwen4-a3b-rule: %d checks, %d failed\n", g_checks, g_failed);
    fflush(stdout);

    return g_failed ? 1 : 0;
}
