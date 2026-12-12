#include "models.h"

#include "loop-cd.h"
#include "llama-impl.h"
#include "llama-graph.h"
#include "llama-memory-hybrid-idx.h"


#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <set>

// qwen4exp_loop: the arch, the cache slots and the v3 adapter weights.
//
// The file carries the trunk of qwen4exp once - prelude, core [start, end), coda - plus the loop
// schema: one workspace entry outside the block index space, one mixer per core block, and one LoRA
// group per projection of a core or coda block. The engine sees n_phys + (passes - 1)*(end - start)
// trunk layers; an extra layer aliases its physical block's weight bytes and keeps its own cache row,
// so a second pass over the core has state without paying for the experts twice.
//
// What is NOT here: the looped graph. The adapter math - the entry at step 0, the per-step mixer, the
// pass-scaled LoRA rows, the coda's rem deltas - runs in the graph, and this patch stops at the
// weights. Running the slots as ordinary blocks is not a substitute: it is a deeper trunk with the
// adapter left out, and the numbers would be neither the file's model nor the stock one.
//
// THE RESERVE, one mechanism (operator decision 4, Dory's shape as 0118 set it up):
//
//   R        = LLAMA_QWEN4EXP_LOOP_PASSES if set, else loop.max_passes;       1..loop.max_passes
//   slots    = n_phys + (R - 1) * (core_end - core_start), fixed at load;     hparams.n_layer_all
//   T        = the pass count of a context: 1..R, set with llama_set_loop_passes, above R refused
//              with the reason and never clamped. loop.count is the file's own T and reaches the
//              caller as loop_passes_default(); it is not what this build runs.
//   graph    = this build runs the trunk once per token, so a graph is built with the file's blocks
//              and no slots (the pass count in effect is 1); a context set above 1 gets no graph and
//              says why, because the looped graph is the package that follows this one.
//
// R is reserved at the artifact's maximum so a served context can raise T without a reload: the slots
// are cache rows, and a row costs state memory, which is what LLAMA_QWEN4EXP_LOOP_PASSES is for. An
// R below the file's loop.count is a contradiction (the reserve could not run the model it describes)
// and a refusal, not a clamp.

// The sites of a block come from llama_model_qwen4exp::site_names and nowhere else, so the loader
// reads a file under exactly the names the graph asks a block for.
template <size_t N>
static void append_sites(std::vector<std::string> & out, const char * const (&names)[N]) {
    out.insert(out.end(), names, names + N);
}

int llama_model_qwen4exp_loop::layer_phys(int il) const {
    return il < n_phys ? il : (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

uint32_t llama_model_qwen4exp_loop::n_layer_physical() const {
    return (uint32_t) n_phys + hparams.n_layer_nextn;
}

int llama_model_qwen4exp_loop::layer_physical(int il) const {
    // the file's numbering and the slot space differ only above the last block: n_layer_all carries
    // the slots, n_layer_nextn the MTP rows behind them, in both spaces
    const int rows = (int) hparams.n_layer();
    if (il < n_phys && il < rows) {
        return il;
    }
    if (il >= rows) {
        return n_phys + (il - rows);
    }
    return layer_phys(il);
}

void llama_model_qwen4exp_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_qwen4exp::load_arch_hparams(ml);

    uint32_t start, end, count, max_passes, coda_lora, hc_count;
    uint32_t g_rank = 0, e_rank = 0, m_rank = 0;   // 0 as read = the key is not in the file
    float    alpha     = 0.0f;   // the optional keys keep their read value out of the refusal
    float    cd_omega  = 0.0f;
    std::string cd_ref;          // empty = the key is absent
    std::string cd_rms_mode;     // empty = the key is absent -> "global"
    bool     cd_rms_match = true;  // the writer's default, and the reference's own call

    // the loop schema is not optional: a qwen4exp_loop file without it is a broken conversion
    ml.get_key(LLM_KV_LOOP_START,            start);
    ml.get_key(LLM_KV_LOOP_END,              end);
    ml.get_key(LLM_KV_LOOP_COUNT,            count);
    ml.get_key(LLM_KV_LOOP_MAX_PASSES,       max_passes);
    ml.get_key(LLM_KV_LOOP_ENTRY_RANK,       e_rank, false);
    ml.get_key(LLM_KV_LOOP_MIXER_RANK,       m_rank, false);
    ml.get_key(LLM_KV_LOOP_GATE_RANK,        g_rank, false);
    ml.get_key(LLM_KV_LOOP_LORA_RANK,        lora_rank);
    ml.get_key(LLM_KV_LOOP_LORA_ALPHA,       alpha, false);
    ml.get_key(LLM_KV_LOOP_CODA_LORA_LAYERS, coda_lora);
    ml.get_key(LLM_KV_LOOP_HC_COUNT,         hc_count);
    ml.get_key(LLM_KV_LOOP_CD_OMEGA,         cd_omega, false);
    ml.get_key(LLM_KV_LOOP_CD_REF,           cd_ref, false);
    // the two mode rails are the converter's --with-mode-keys output. A file written without it carries
    // neither, which is not a defect: the defaults below are what the reference's own call runs.
    ml.get_key(LLM_KV_LOOP_CD_RMS_MODE,      cd_rms_mode, false);
    ml.get_key(LLM_KV_LOOP_CD_RMS_MATCH,     cd_rms_match, false);

    const auto fail = [&](const std::string & msg) {
        throw std::runtime_error(format("qwen4exp_loop: %s", msg.c_str()));
    };

    n_phys       = (int) hparams.n_layer();
    core_start   = start;
    core_end     = end;
    lora_alpha   = alpha;
    gate_rank    = g_rank;
    // The entry and the mixer have their own keys, which is what the converter writes today. Files
    // from before that split carry only loop.gate_rank, and gate_rank in 0137 is the rank of the
    // loop's gate projections - neither the LoRA rank nor a mixer width - so it serves as the
    // fallback for the two widths and for nothing else. The entry and the mixer may differ (the v4
    // recipe does), so they are never conflated: each is checked against its own tensors.
    entry_rank   = e_rank ? e_rank : g_rank;
    mixer_rank   = m_rank ? m_rank : g_rank;

    // an MTP block is optional: the shipped Flash-Next GGUF is 48 blocks with no nextn_predict_layers
    // and its MTP head arrives as a separate file. n_layer_nextn 0 maps no rows and the slot space
    // ends with the coda; anything above 0 stays behind the slots, as a file with one does.
    if (start == 0 || start >= end || end > (uint32_t) n_phys) {
        fail(format("core [%u, %u) is empty or runs past the %d blocks of the file", start, end, n_phys));
    }
    // Reverted to the reference's rule (class: code). loop.coda_lora_layers counts the
    // ADAPTED blocks behind the core: coda_end = min(n_layers, core_end + coda_lora_layers) wraps
    // [core_end, coda_end) (looped_qwen-next model.py:309-311), and the coda then runs the WHOLE tail,
    // `for lid in range(self.loop_cfg.core_end, n_layers)` (:804), unadapted beyond coda_end. The
    // shipped Flash-Next artifact is that shape: 48 blocks, core 16..32, coda_lora_layers 8, so blocks
    // 40..47 run with no adapter. Only a coda LARGER than the post-core range is impossible; the graph
    // walks to n_phys - 1 (see build_arch_graph). 0424 required equality here, which refused the
    // artifact's own file; the 27B graph has always read the key this way (qwen35-loop.cpp:844-855).
    if (coda_lora > (uint32_t) (n_phys - (int) end)) {
        fail(format("loop.coda_lora_layers %u is more than the %d blocks between the core end %u and block %d",
                    coda_lora, n_phys - (int) end, end, n_phys));
    }
    // defect D2: the coda is the first coda_lora blocks behind the core and loop_coda is sized by
    // n_coda. Reading the key into a local and leaving n_coda at 0 made every coda LoRA tensor a
    // leftover and the resize a no-op, so the adapter behind the core silently disappeared.
    n_coda = coda_lora;
    if (max_passes < 1 || count < 1 || count > max_passes) {
        fail(format("loop.count %u is outside 1..loop.max_passes %u", count, max_passes));
    }
    if (!lora_rank) {
        fail("loop.lora_rank is missing or zero, the width every adapter LoRA leaf is checked against");
    }
    if (!entry_rank) {
        fail("no entry width: the file has neither loop.entry_rank nor loop.gate_rank");
    }
    if (!mixer_rank) {
        fail("no mixer width: the file has neither loop.mixer_rank nor loop.gate_rank");
    }
    if (alpha <= 0.0f) {
        fail(format("loop.lora_alpha must be positive, got %g", (double) alpha));
    }
    if (hc_count != hparams.dsv4_hc_mult) {
        fail(format("loop.hc_count %u disagrees with the arch's hyper-connection count %u",
                    hc_count, hparams.dsv4_hc_mult));
    }
    // The LoopCD knobs are the artifact's setting, not this build's choice: the v3 sidecar trains
    // cd_ref "prev", so refusing anything but "first" would refuse the shipped file. The loader checks
    // the domain and hands the value to the model (hparams, where the graph and the CD arm read it);
    // the math and its inertness tests are the LoopCD patches', and SPEC 9 needs the arm with omega on.
    if (cd_omega < 0.0f || cd_omega > 1.0f) {
        fail(format("loop.cd_omega %g is outside 0..1", (double) cd_omega));
    }
    int cd_ref_mode;
    if (cd_ref.empty() || cd_ref == "first") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_FIRST;   // an absent key is the reference adapter's value
    } else if (cd_ref == "prev") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_PREV;
    } else if (cd_ref == "absent") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_ABSENT;
    } else {
        fail(format("loop.cd_ref '%s' is not one of first, prev, absent", cd_ref.c_str()));
    }
    // LoopCD's extent and its renormalisation. The reference's config refuses any other mode string
    // (loop_math.py:87-88) and defaults to "global" (loop_math.py:139), so an unknown one is a broken
    // conversion here too rather than a reason to guess: the two arms are different arithmetic and a
    // silent fallback would move the answer without anything saying so.
    int cd_rms_mode_v = LLAMA_LOOP_CD_RMS_GLOBAL;
    if (cd_rms_mode.empty() || cd_rms_mode == "global") {
        cd_rms_mode_v = LLAMA_LOOP_CD_RMS_GLOBAL;
    } else if (cd_rms_mode == "per_stream") {
        cd_rms_mode_v = LLAMA_LOOP_CD_RMS_PER_STREAM;
    } else {
        fail(format("loop.loop_cd_rms_mode '%s' is not one of global, per_stream", cd_rms_mode.c_str()));
    }
    hparams.loop_cd_omega     = cd_omega;
    hparams.loop_cd_ref       = cd_ref_mode;
    hparams.loop_cd_rms_mode  = cd_rms_mode_v;
    hparams.loop_cd_rms_match = cd_rms_match;
    hparams.loop_entry_rank = entry_rank;
    hparams.loop_mixer_rank = mixer_rank;
    hparams.loop_lora_rank  = lora_rank;

    n_passes       = max_passes;   // the reserve: at the artifact's maximum unless the env says less
    n_passes_max   = max_passes;   // the ceiling of the env, of the context and of the gates
    n_passes_file  = count;        // the file's own pass count, for the looped graph
    if (const char * env = getenv("LLAMA_QWEN4EXP_LOOP_PASSES")) {
        const int want = atoi(env);
        if (want < 1 || (uint32_t) want > max_passes) {
            fail(format("LLAMA_QWEN4EXP_LOOP_PASSES=%d is outside 1..%u", want, max_passes));
        }
        if ((uint32_t) want < count) {
            fail(format("a reserve of %d passes cannot run loop.count %u of this file", want, count));
        }
        n_passes = (uint32_t) want;
    }

    const int n_core = (int) (end - start);
    const int n_nextn = (int) hparams.n_layer_nextn;
    n_slot = n_phys + (int) (n_passes - 1) * n_core;
    if (n_slot + n_nextn > LLAMA_MAX_LAYERS) {
        fail(format("%d cache slots for %u passes exceed the maximum of %d layers", n_slot, n_passes, LLAMA_MAX_LAYERS));
    }

    LLAMA_LOG_INFO("%s: ranks entry %u, mixer %u, lora %u (alpha %g)%s\n", __func__,
            entry_rank, mixer_rank, lora_rank, (double) alpha,
            e_rank && m_rank ? "" : ", from loop.gate_rank");

    LLAMA_LOG_INFO("%s: %d blocks + %d MTP, core [%u, %u), %u passes reserved (the file runs %u of at "
                   "most %u), %d cache slots\n",
            __func__, n_phys, (int) hparams.n_layer_nextn, start, end, n_passes, n_passes_file,
            n_passes_max, n_slot);

    // the per-layer rows are filled at the end of load_arch_tensors, where the file's own numbering
    // is still in use for the trunk and the MTP block

    hparams.n_layer_all = n_slot + n_nextn;
}

void llama_model_qwen4exp_loop::load_arch_tensors(llama_model_loader & ml) {
#undef  LLAMA_LOG
#undef  tensor_name
#define LLAMA_LOG(...)  llama_log_internal("qwen4exp_loop: %s: "         __VA_ARGS__)
#define tensor_name(...) llm_tn_type_name(llm_tensor_name(lltype, __VA_ARGS__))

    auto & hparams = model->hparams;
    const auto   lltype  = model->arch;

    // a broken loop file is a refusal, not a fallback: the message names the key or tensor and what
    // the schema wanted, so the fixer does not have to read this file to find it
#define fail(msg) throw std::runtime_error(std::string("qwen4exp_loop: ") + (msg))

    const auto & tn = [lltype](llm_tensor t, const char * sfx, int bid) {
        return LLM_TN_IMPL(lltype, t, sfx, bid, -1);
    };

    const int n_phys            = (int) this->n_phys;
    const int n_slot            = (int) this->n_slot;
    const int n_nextn           = (int) hparams.n_layer_nextn;
    const int n_layer_all_file  = n_phys + n_nextn;   // the file's own numbering, blocks then MTP

    // the trunk and the MTP block load exactly as a plain qwen4exp file would: the slot space does
    // not exist yet, and T=1 must reach the stock code with the same numbering it has always seen
    hparams.n_layer_all = n_layer_all_file;

    llama_model_qwen4exp::load_arch_tensors(ml);

    // the adapter runs on the fused hyper-connection stream: H is its flat width, GR the gate rows a
    // complete file carries. Everything else, the loader takes from the file.
    const int64_t P      = hparams.n_embd * (int64_t) hparams.dsv4_hc_mult;
    const int64_t GR     = (int64_t) (n_passes_max - 1);
    const int64_t rank   = (int64_t) lora_rank;    // every LoRA leaf, never gate_rank
    const int64_t ek     = (int64_t) entry_rank;   // the workspace entry's width
    const int64_t mk     = (int64_t) mixer_rank;   // the cross-pass mixer's width
    const int     flags  = 0;   // the loop schema is required: a missing adapter tensor is a broken file

    // every tensor the loop loader claimed, so the leftovers can be skipped by name below
    std::set<std::string> asked;

    // The shapes come from the file, not from arithmetic on the trunk: the per-layer widths of the
    // fused HC stream are the trunk loader's own business. What is checked here is the loop schema,
    // SPEC 1.1 to 1.3 measured against the adapter's own header - a file that breaks it is a
    // different model, not a different size, and saying so is the whole art of a clean refusal.
    const auto file_shape = [&](const std::string & key, int ndim) {
        const auto * m = ml.get_tensor_meta(key.c_str());
        if (!m) {
            fail(format("tensor '%s' is missing", key.c_str()));
        }
        if ((int) ggml_n_dims(m) != ndim) {
            fail(format("tensor '%s' has %d dimensions, the loop schema wants %d", key.c_str(), (int) ggml_n_dims(m), ndim));
        }
        std::array<int64_t, GGML_MAX_DIMS> ne;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            ne[i] = i < ndim ? m->ne[i] : 1;
        }
        return ne;
    };

    const auto shape_str = [](const std::array<int64_t, GGML_MAX_DIMS> & ne, int ndim) {
        std::string s;
        for (int i = 0; i < ndim; ++i) {
            s += (i ? "x" : "") + std::to_string(ne[i]);
        }
        return s;
    };

    // the strict form, for the 1-D leaves: [d]
    const auto want = [&](const std::string & key, const std::array<int64_t, GGML_MAX_DIMS> & ne, int64_t d) {
        if (ne[0] != d || ne[1] != 1) {
            fail(format("tensor '%s' is [%s], the loop schema wants [%ld]", key.c_str(),
                        shape_str(ne, 2).c_str(), (long) d));
        }
    };

    // The 2-D leaves are checked as an unordered pair. A Linear weight of torch shape [out, in]
    // reaches GGUF either as [in, out] (the converter's usual reversal) or as [out, in], and this
    // package runs no loop math, so it does not get to decide which: it decides that the two
    // dimensions are the pair the schema names and nothing else. Pinning the orientation is the
    // graph package's first job, against the converter it ships with.
    const auto want_pair = [&](const std::string & key, const std::array<int64_t, GGML_MAX_DIMS> & ne,
                               int64_t a, int64_t b) {
        const bool fwd = ne[0] == a && ne[1] == b;
        const bool rev = ne[0] == b && ne[1] == a;
        if (!fwd && !rev) {
            fail(format("tensor '%s' is [%s], the loop schema wants [%ld,%ld] in either order", key.c_str(),
                        shape_str(ne, 2).c_str(), (long) a, (long) b));
        }
    };

    // one tensor of the loop schema: claimed by name, taken at the file's dimensions, checked against
    // the schema, and created in the block's tensor list so the model owns and frees it
    // a 1-D leaf of the flat HC width, or of nothing else
    const auto loop_vec = [&](llm_tensor kid, const std::string & suffix, int bid) {
        const std::string sfx = suffix;
        const std::string key = (std::string) tn(kid, sfx.c_str(), bid);
        asked.insert(key);
        const auto ne         = file_shape(key, 1);
        want(key, ne, P);
        return create_tensor(tn(kid, sfx.c_str(), bid), { ne[0], 1, 1, 1 }, flags);
    };

    // a 2-D leaf, checked as an unordered pair of dimensions (see want_pair)
    const auto loop_mat = [&](llm_tensor kid, const std::string & suffix, int bid, int64_t a, int64_t b) {
        const std::string sfx = suffix;
        const std::string key = (std::string) tn(kid, sfx.c_str(), bid);
        asked.insert(key);
        const auto ne         = file_shape(key, 2);
        want_pair(key, ne, a, b);
        auto * tt = create_tensor(tn(kid, sfx.c_str(), bid), { ne[0], ne[1], 1, 1 }, flags);
        return tt;
    };

    // one pass or remainder gate: max_passes - 1 rows of the width it gates
    const auto loop_gate = [&](llm_tensor kid, const std::string & suffix, int bid, int64_t width) {
        return loop_mat(kid, suffix, bid, GR, width);
    };

    // one block's LoRA sites, by the block type read off the trunk (SPEC 1.3): lora_a is [rank, in],
    // lora_b is [out, rank], both in the trunk's own widths. A core step carries the site's pass and
    // remainder gates, one [max_passes - 1, rank] tensor each; a coda step runs once and carries
    // neither, which is why the schema differs by block.
    const auto load_block_loras = [&](int il, loop_block & lb, bool core) {
        const bool full  = !hparams.is_recr(il);
        const bool dense = hparams.is_dense_mlp(il) != 0;

        std::vector<std::string> subs;
        // what a block of this kind carries: its attention family and its MLP family
        if (full)  append_sites(subs, site_names::self_attn);
        else       append_sites(subs, site_names::linear_attn);
        if (dense) append_sites(subs, site_names::mlp_dense);
        else       append_sites(subs, site_names::mlp_moe);

        for (const auto & sp : subs) {
            loop_lora l;
            l.subpath = sp;

            const std::string sa = sp + ".lora_a";
            const std::string sb = sp + ".lora_b";
            const std::string ka = (std::string) tn(LLM_TENSOR_LOOP_LORA, sa.c_str(), il);
            const std::string kb = (std::string) tn(LLM_TENSOR_LOOP_LORA, sb.c_str(), il);
            asked.insert(ka);
            asked.insert(kb);

            // lora_a narrows the site's input to the rank, lora_b widens it back out: the pair is
            // [in, rank] and [rank, out], and the trunk decides in and out, not this loader
            const auto na = file_shape(ka, 2);
            const auto nb = file_shape(kb, 2);
            const bool a_ok = (na[0] == rank || na[1] == rank) && na[0] != na[1];
            const bool b_ok = (nb[0] == rank || nb[1] == rank) && nb[0] != nb[1];
            if (!a_ok || !b_ok) {
                fail(format("site '%s' is [%s] and [%s], a rank-%ld LoRA wants one %ld side each",
                            sp.c_str(), shape_str(na, 2).c_str(), shape_str(nb, 2).c_str(),
                            (long) rank, (long) rank));
            }
            l.a = create_tensor(tn(LLM_TENSOR_LOOP_LORA, sa.c_str(), il), { na[0], na[1], na[2], na[3] }, flags);
            l.b = create_tensor(tn(LLM_TENSOR_LOOP_LORA, sb.c_str(), il), { nb[0], nb[1], nb[2], nb[3] }, flags);

            if (core) {
                const std::string sp_ = sp + ".pass_delta";
                const std::string sr_ = sp + ".rem_delta";
                const std::string kp  = (std::string) tn(LLM_TENSOR_LOOP_LORA, sp_.c_str(), il);
                const std::string kr  = (std::string) tn(LLM_TENSOR_LOOP_LORA, sr_.c_str(), il);
                asked.insert(kp);
                asked.insert(kr);
                const auto nd = file_shape(kp, 2);
                want_pair(kp, nd, GR, rank);
                l.pass = create_tensor(tn(LLM_TENSOR_LOOP_LORA, sp_.c_str(), il), { nd[0], nd[1], nd[2], nd[3] }, flags);
                const auto nr = file_shape(kr, 2);
                want_pair(kr, nr, GR, rank);
                l.rem  = create_tensor(tn(LLM_TENSOR_LOOP_LORA, sr_.c_str(), il), { nr[0], nr[1], nr[2], nr[3] }, flags);
            }
            // self_attn.q_proj is the one site whose engine tensor is a fusion: qwen4exp.cpp builds
            // wq with the qkv split, so its rows are [q | gate] (create_tensor_qkv, and the graph
            // reads attn_q and attn_gate from the one tensor). A LoRA of any other output width has
            // no defined place in it, and "the first half, presumably" is an assumption about the
            // converter rather than a fact this file can check, so the width is pinned to the engine
            // tensor - the same way every other site is pinned to its trunk's n_embd.
            if (sp == "self_attn.q_proj" && model->layers[il].wq) {
                const int64_t out = nb[0] == rank ? nb[1] : nb[0];
                if (out != model->layers[il].wq->ne[1]) {
                    fail(format("site '%s' adapts %ld rows, the engine's fused q projection is %ld ([q|gate]); "
                                "an adapter over half of it would have to be applied at an offset no key names",
                                sp.c_str(), (long) out, (long) model->layers[il].wq->ne[1]));
                }
            }
            lb.loras.push_back(std::move(l));
        }
    };

    // one cross-pass mixer, the nine tensors of SPEC 1.2
    const auto load_mixer = [&](int il, loop_block & lb) {
        lb.mix_norm = loop_vec(LLM_TENSOR_LOOP_MIXER, "norm.weight", il);
        lb.mix_a    = loop_mat(LLM_TENSOR_LOOP_MIXER, "mix_a", il, mk, P);
        lb.mix_b    = loop_mat(LLM_TENSOR_LOOP_MIXER, "mix_b", il, P, mk);
        lb.gamma    = loop_vec(LLM_TENSOR_LOOP_MIXER, "gamma", il);
        lb.delta_k  = loop_vec(LLM_TENSOR_LOOP_MIXER, "delta_kappa", il);
        lb.gamma_p  = loop_gate(LLM_TENSOR_LOOP_MIXER, "gamma_pass", il, P);
        lb.gamma_r  = loop_gate(LLM_TENSOR_LOOP_MIXER, "gamma_rem", il, P);
        lb.dkappa_p = loop_gate(LLM_TENSOR_LOOP_MIXER, "dkappa_pass", il, P);
        lb.dkappa_r = loop_gate(LLM_TENSOR_LOOP_MIXER, "dkappa_rem", il, P);
    };

    loop_layers.clear();
    loop_layers.resize(core_end - core_start);
    for (uint32_t i = 0; i < core_end - core_start; ++i) {
        const int il = (int) (core_start + i);
        loop_block lb;
        load_mixer(il, lb);
        load_block_loras(il, lb, true);
        loop_layers[i] = std::move(lb);
    }

    loop_coda.clear();
    loop_coda.resize(n_coda);
    for (uint32_t j = 0; j < n_coda; ++j) {
        const int il = (int) (core_end + j);
        loop_block lb;
        load_block_loras(il, lb, false);   // a coda step has no mixer and no pass gates
        loop_coda[j] = std::move(lb);
    }

    // the workspace entry: one instance for every core pass, outside the block index space (SPEC 1.1)
    ws.entry_a      = loop_mat(LLM_TENSOR_LOOP_WS, "entry_a",      -1, ek, 2 * P);
    ws.entry_b      = loop_mat(LLM_TENSOR_LOOP_WS, "entry_b",      -1, P, ek);
    ws.g_state_base = loop_vec(LLM_TENSOR_LOOP_WS, "g_state_base", -1);
    ws.g_state_pass = loop_gate(LLM_TENSOR_LOOP_WS, "g_state_pass", -1, P);
    ws.g_state_rem  = loop_gate(LLM_TENSOR_LOOP_WS, "g_state_rem",  -1, P);
    ws.g_mix_base   = loop_vec(LLM_TENSOR_LOOP_WS, "g_mix_base",    -1);
    ws.g_mix_pass   = loop_gate(LLM_TENSOR_LOOP_WS, "g_mix_pass",   -1, P);
    ws.g_mix_rem    = loop_gate(LLM_TENSOR_LOOP_WS, "g_mix_rem",    -1, P);
    ws.norm_a       = loop_vec(LLM_TENSOR_LOOP_WS, "norm_a.weight", -1);
    ws.norm_s       = loop_vec(LLM_TENSOR_LOOP_WS, "norm_s.weight", -1);

    // the loader's contract, second half: a loop tensor this build has no use for is skipped, not
    // refused - the dflash bridges of the v3 checkpoint are the case in point. Skipping is what keeps
    // the file's tensor count and the model's in sync (done_getting_tensors).
    size_t n_skipped = 0;
    for (const auto & w : ml.weights_map) {
        const std::string & name = w.first;
        if (asked.count(name)) {
            continue;
        }

        llm_tensor    kid;
        int           bid    = -1;
        std::string   suffix;

        if (name.compare(0, 15, "dflash_bridges.") == 0) {
            kid    = LLM_TENSOR_LOOP_DFLASH;                       // the family keeps its own name
            suffix = name.substr(std::string("dflash_bridges.").size());
            bid    = -1;
        } else if (name.compare(0, 5, "loop.") == 0) {
            kid    = LLM_TENSOR_LOOP_EXTRA;
            suffix = name.substr(5);
        } else if (sscanf(name.c_str(), "blk.%d.", &bid) == 1 && name.find(".loop_mixer.") != std::string::npos) {
            kid    = LLM_TENSOR_LOOP_MIXER;
            suffix = name.substr(name.find(".loop_mixer.") + std::string(".loop_mixer.").size());
        } else if (sscanf(name.c_str(), "blk.%d.", &bid) == 1 && name.find(".loop_lora.") != std::string::npos) {
            kid    = LLM_TENSOR_LOOP_LORA;
            suffix = name.substr(name.find(".loop_lora.") + std::string(".loop_lora.").size());
        } else {
            continue;   // not the loop schema: the trunk loader decided about this one
        }

        // the skip path checks the shape against the file before it drops the tensor, so ask with the
        // file's own dimensions
        const ggml_tensor * t_meta = ml.get_tensor_meta(name.c_str());
        if (!t_meta) {
            continue;
        }
        switch (ggml_n_dims(t_meta)) {
            case 1: create_tensor(tn(kid, suffix.c_str(), bid), { t_meta->ne[0] }, TENSOR_SKIP); break;
            case 2: create_tensor(tn(kid, suffix.c_str(), bid), { t_meta->ne[0], t_meta->ne[1] }, TENSOR_SKIP); break;
            case 3: create_tensor(tn(kid, suffix.c_str(), bid), { t_meta->ne[0], t_meta->ne[1], t_meta->ne[2] }, TENSOR_SKIP); break;
            default: create_tensor(tn(kid, suffix.c_str(), bid),
                    { t_meta->ne[0], t_meta->ne[1], t_meta->ne[2], t_meta->ne[3] }, TENSOR_SKIP); break;
        }
        ++n_skipped;
    }
    if (n_skipped) {
        LLAMA_LOG_WARN("%s: skipped %zu loop tensors this build does not use\n", __func__, n_skipped);
    }

    // the MTP block ends up behind the slots and every slot carries its physical block's per-layer
    // flags, so the memory sizes a slot like the block it shares bytes with. The file's rows stay
    // untouched until here, because the trunk and the MTP block load in the file's own numbering.
    struct row {
        uint32_t n_head, n_head_kv, n_ff, n_ff_exp, n_expert_used;
        uint32_t rope_pattern;
        uint32_t is_swa, is_recr, is_mlp_only, is_dense_mlp, is_indexer_full;
        bool       is_ple;
        float    xielu_alpha_n, xielu_alpha_p, xielu_beta, xielu_eps;
        uint32_t dsv4_compress_ratio;
        int32_t  deepstack_mapping;
        float    swiglu_clamp_exp, swiglu_clamp_shexp;
    };

    const auto get_row = [&](int il) {
        return row {
            hparams.n_head_arr[il],          hparams.n_head_kv_arr[il],
            hparams.n_ff_arr[il],            hparams.n_ff_exp_arr[il],
            hparams.n_expert_used_arr[il],   hparams.rope_pattern[il],
            hparams.is_swa_impl[il],         hparams.is_recr_impl[il],
            hparams.is_mlp_only_impl[il],    hparams.is_dense_mlp_impl[il],
            hparams.is_indexer_full_impl[il], hparams.is_ple_impl.test(il),
            hparams.xielu_alpha_n[il],       hparams.xielu_alpha_p[il],
            hparams.xielu_beta[il],          hparams.xielu_eps[il],
            hparams.dsv4_compress_ratios[il], hparams.deepstack_mapping_arr[il],
            hparams.swiglu_clamp_exp[il],    hparams.swiglu_clamp_shexp[il],
        };
    };

    const auto set_row = [&](int il, const row & r) {
        hparams.n_head_arr[il]            = r.n_head;
        hparams.n_head_kv_arr[il]         = r.n_head_kv;
        hparams.n_ff_arr[il]              = r.n_ff;
        hparams.n_ff_exp_arr[il]          = r.n_ff_exp;
        hparams.n_expert_used_arr[il]     = r.n_expert_used;
        hparams.rope_pattern[il]          = r.rope_pattern;
        hparams.is_swa_impl[il]           = r.is_swa;
        hparams.is_recr_impl[il]          = r.is_recr;
        hparams.is_mlp_only_impl[il]      = r.is_mlp_only;
        hparams.is_dense_mlp_impl[il]     = r.is_dense_mlp;
        hparams.is_indexer_full_impl[il]  = r.is_indexer_full;
        hparams.is_ple_impl.set(il, r.is_ple);
        hparams.xielu_alpha_n[il]         = r.xielu_alpha_n;
        hparams.xielu_alpha_p[il]         = r.xielu_alpha_p;
        hparams.xielu_beta[il]            = r.xielu_beta;
        hparams.xielu_eps[il]             = r.xielu_eps;
        hparams.dsv4_compress_ratios[il]  = r.dsv4_compress_ratio;
        hparams.deepstack_mapping_arr[il] = r.deepstack_mapping;
        hparams.swiglu_clamp_exp[il]      = r.swiglu_clamp_exp;
        hparams.swiglu_clamp_shexp[il]    = r.swiglu_clamp_shexp;
    };

    layers.resize(n_slot + n_nextn);

    // the first pass slot takes the row the MTP block had in the file, so the MTP row is snapshotted
    // before the slots are filled and written back behind them
    std::vector<row> mtp;
    for (int k = 0; k < n_nextn; ++k) {
        mtp.push_back(get_row(n_phys + k));
    }
    for (int il = n_phys; il < n_slot; ++il) {
        set_row(il, get_row(layer_phys(il)));
    }
    for (int k = 0; k < n_nextn; ++k) {
        set_row(n_slot + k, mtp[k]);
    }

    // the MTP block's tensors move with it; the slots alias their block in post_arch_tensors()
    std::vector<llama_layer> mtp_layers;
    for (int k = 0; k < n_nextn; ++k) {
        mtp_layers.push_back(std::move(layers[n_phys + k]));
    }
    for (int k = 0; k < n_nextn; ++k) {
        layers[n_slot + k] = std::move(mtp_layers[k]);
    }

    hparams.n_layer_all = n_slot + n_nextn;
}

void llama_model_qwen4exp_loop::post_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen4exp::post_arch_tensors(ml);

    for (int il = n_phys; il < n_slot; ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

//
// LoopCD-Hidden and its rails (SPEC 3, 8 C1-C3).
//
// The reference is apply_loop_cd_hidden in loopedqwen-next's loop_math.py:508-536 (with rms_match at
// :36-40 and RMS_EPS 1e-6 at :23) and, for the two numerical rails, the loopedqwen vLLM plugin's
// loop_guards.py: detect_outlier_mask_fp32 at :52-60, outlier_guarded_loopcd_hidden at :291-317 and
// riccati_damp_step at :397-433, called as in modeling_looped_qwen3_5.py:1093-1193. Evidence class:
// code, read at the lines named.
//
// Prior art inside the engine: ggml has no rms-match and no mask count. ggml_norm_clip does bound a
// row's L2 norm, but its bound is a float fixed at build time, and the damper's bound is rho times the
// PREVIOUS step's norm, which is a tensor - so both builders are composed from the primitives, in f32.
// The reference does its guard arithmetic in float64; the engine has no f64 graph type, which is what
// the tolerances in the tests of 0412 measure rather than hide.
//

// a group's statistics run over the group's whole width, one row per token (or per token and stream):
// the stream is [n_embd, hc, n_tokens], contiguous, and ggml reduces the FIRST axis, so the block is
// read as [n_cols, 1, n_tokens] views. A view never copies: the global extent is the block itself.
static ggml_tensor * cd_group_view(ggml_context * ctx, ggml_tensor * t, int64_t n_embd, int64_t hc,
                                   int64_t ntok, int64_t stream, bool per_stream) {
    const int64_t cols  = per_stream ? n_embd : n_embd*hc;
    const size_t  esize = ggml_element_size(t);

    if (per_stream) {
        GGML_ASSERT(t->ne[1] == hc && (t->ne[0] == n_embd || cols == t->ne[0]*t->ne[1]));
        // one stream of the block: ne1 1 so nb1 is irrelevant, and the token stride nb2 is the WHOLE
        // block's width, not the stream's - the streams of a token are adjacent, the tokens are hc*
        // n_embd apart
        return ggml_view_3d(ctx, t, n_embd, 1, ntok,
                esize*n_embd, esize*n_embd*hc, (size_t) stream*esize*n_embd);
    }
    (void) stream;
    return ggml_view_3d(ctx, t, cols, 1, ntok, esize*cols, esize*cols, 0);
}

static ggml_tensor * cd_f32(ggml_context * ctx, ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx, t, GGML_TYPE_F32);
}

// a constant of the reduction's shape [1,1,ntok], the idiom the loop's gates already use (line 689)
static ggml_tensor * cd_const(ggml_context * ctx, ggml_tensor * like, float v) {
    return ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, like->ne[2]), v);
}

// sqrt(mean(x^2) + eps) over the group, per row: loop_math.py:37-38 with the mean written as a sum,
// which is what ggml's row reduction is. n_cols is exact in float for these widths.
static ggml_tensor * cd_rms(ggml_context * ctx, ggml_tensor * x, int64_t n_cols) {
    ggml_tensor * ms = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, x, x)), 1.0f / (float) n_cols);
    return ggml_sqrt(ctx, ggml_add(ctx, ms, cd_const(ctx, x, LOOP_CD_RMS_EPS)));
}

// one group of the block, both sides [n_cols, 1, ntok] and f32, out the same shape.
static ggml_tensor * cd_group(ggml_context * ctx, ggml_tensor * mf, ggml_tensor * rf,
                              float omega, bool rms_match, float outlier_thresh, int64_t n_cols) {
    // ext = mf + omega * (mf - rf) (loop_math.py:527), with the delta zeroed where the rail flags
    ggml_tensor * d    = ggml_sub(ctx, mf, rf);
    ggml_tensor * over = nullptr;

    // detect_outlier_mask_fp32 (loop_guards.py:52-60): flag = |mf| > thresh*rms(mf), and a threshold of
    // 0 or one that is not finite flags nothing, which is the plain arithmetic of line 527. ggml_step
    // is strictly greater, so 1 - step(|mf| - lim) is exactly the reference's <=.
    ggml_tensor * keep = nullptr;
    if (outlier_thresh > 0.0f && std::isfinite(outlier_thresh)) {
        ggml_tensor * lim = ggml_scale(ctx, cd_rms(ctx, mf, n_cols), outlier_thresh);
        // ggml_step is strictly greater, so this is the reference's <= inverted: over 1 where |mf| > lim
        over = ggml_step(ctx, ggml_sub(ctx, ggml_abs(ctx, mf), lim));
        keep = ggml_add(ctx, ggml_scale(ctx, over, -1.0f), cd_const(ctx, over, 1.0f));
        d    = ggml_mul(ctx, d, keep);
    }

    ggml_tensor * ext = ggml_add(ctx, mf, ggml_scale(ctx, d, omega));

    if (!rms_match) {
        // the mode that takes no rms at all: loop_math.py:534's `if rms_match_streams` not taken
        return ext;
    }

    if (!keep) {
        // rms_match(ext, mf) = ext * (sqrt(mean(mf^2)+eps) / sqrt(mean(ext^2)+eps)), loop_math.py:36-40
        return ggml_mul(ctx, ext, ggml_div(ctx, cd_rms(ctx, mf, n_cols), cd_rms(ctx, ext, n_cols)));
    }

    // outlier_guarded_loopcd_hidden (loop_guards.py:291-317): both sums run over the KEPT channels and
    // divide by their count, so a flagged channel leaves the scale of the others alone. cs = max(cnt, 1)
    // is ggml_clamp; the reference's `where(cnt > 0, ..., src)` needs no node, because cnt 0 makes both
    // sums 0, the scale 1 and ext equal to mf, which is what that branch returns.
    ggml_tensor * cs  = ggml_clamp(ctx, ggml_sum_rows(ctx, keep), 1.0f, (float) n_cols);
    ggml_tensor * ek  = ggml_mul(ctx, ext, keep);
    ggml_tensor * mk  = ggml_mul(ctx, mf, keep);
    ggml_tensor * src = ggml_sqrt(ctx, ggml_add(ctx, ggml_div(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, ek, ek)), cs),
                                                cd_const(ctx, ek, LOOP_CD_RMS_EPS)));
    ggml_tensor * ref = ggml_sqrt(ctx, ggml_add(ctx, ggml_div(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, mk, mk)), cs),
                                                cd_const(ctx, mk, LOOP_CD_RMS_EPS)));
    ext = ggml_mul(ctx, ext, ggml_div(ctx, ref, src));

    // where(keep, ext, mf), written as ext*keep + mf*over so that both branches are EXACT in f32: a
    // kept channel gets ext*1 + mf*0 = ext with its bits, a flagged one gets 0 + mf*1 = mf with its
    // bits (loop_guards.py:317). The algebraic form mf + keep*(ext - mf) is not, because
    // mf + (ext - mf) is not ext in floating point, and that would make a mask that flags nothing a
    // different answer than no mask at all - which is what 0412's C2 measures.
    return ggml_add(ctx, ggml_mul(ctx, ext, keep), ggml_mul(ctx, mf, over));
}

struct ggml_tensor * loop_cd_hidden(struct ggml_context * ctx, struct ggml_tensor * mf,
                                    struct ggml_tensor * rf, float omega, int rms_mode,
                                    bool rms_match, float outlier_thresh) {
    GGML_ASSERT(mf != nullptr && "LoopCD with no stream to condition");

    // loop_math.py:519-520 returns final_stream, the tensor itself, before orig_dtype is even read.
    // This is the shipped artifact's path: the sidecar's cd_omega is 0.0, so not one node is built and
    // the graph stays what 0411 builds. 0412's C1 is this line, bit for bit.
    if (omega == 0.0f) {
        return mf;
    }

    GGML_ASSERT(rf != nullptr && "LoopCD with a live omega and no reference step");
    GGML_ASSERT(rms_mode == LLAMA_LOOP_CD_RMS_GLOBAL || rms_mode == LLAMA_LOOP_CD_RMS_PER_STREAM);
    GGML_ASSERT(mf->ne[0] == rf->ne[0] && mf->ne[1] == rf->ne[1] && mf->ne[2] == rf->ne[2] &&
            "a LoopCD reference step of another shape than the stream");

    const int64_t n_embd = mf->ne[0];
    const int64_t hc     = mf->ne[1] ? mf->ne[1] : 1;
    const int64_t ntok   = mf->ne[2] ? mf->ne[2] : 1;

    ggml_tensor * a = cd_f32(ctx, mf);   // the last core exit, in f32 (loop_math.py:522 mf_flat)
    ggml_tensor * b = cd_f32(ctx, rf);   // the reference step, in f32 (loop_math.py:523 rf_flat)

    // global: one group per token, the whole hc*hidden vector (loop_math.py:521-534, no reshape).
    // per_stream: hc groups per token, the block read [..., hc, hidden] (:537-541), joined back in
    // stream order by concat on dim 1, which is the flatten(-2) of :541 in this layout.
    const bool      per_stream = rms_mode == LLAMA_LOOP_CD_RMS_PER_STREAM;
    const int64_t   n_group    = per_stream ? hc : 1;
    const int64_t   cols       = per_stream ? n_embd : n_embd*hc;

    ggml_tensor * res = nullptr;
    for (int64_t i = 0; i < n_group; ++i) {
        ggml_tensor * g = cd_group(ctx,
                cd_group_view(ctx, a, n_embd, hc, ntok, i, per_stream),
                cd_group_view(ctx, b, n_embd, hc, ntok, i, per_stream),
                omega, rms_match, outlier_thresh, cols);
        res = res == nullptr ? g : ggml_concat(ctx, res, g, 1);
    }

    // the global extent reduced the block as one row per token, so its result is [hc*n_embd, 1, n];
    // the block's own shape is what the coda and the head mixer read, and the per_stream concat
    // already has it. flatten(-2) of loop_math.py:541 is the same statement in the other order.
    if (res->ne[0] != mf->ne[0] || res->ne[1] != mf->ne[1] || res->ne[2] != mf->ne[2]) {
        GGML_ASSERT(res->ne[0] == mf->ne[0]*mf->ne[1] && "a LoopCD result that is not the block");
        res = ggml_reshape_3d(ctx, res, mf->ne[0], mf->ne[1], mf->ne[2]);
    }

    // the cast back to the stream's own dtype happens after the match, as it does at :536 and :541
    if (res->type != mf->type) {
        res = ggml_cast(ctx, res, mf->type);
    }
    return res;
}

struct ggml_tensor * loop_riccati_damp(struct ggml_context * ctx, struct ggml_tensor * h_prev,
                                       struct ggml_tensor * h_cand,
                                       const struct ggml_tensor * prev_delta, float rho_guard,
                                       int pass_idx, int min_pass_idx) {
    // the three early returns of the reference, in order: the invalid domain, the pass gate of
    // loop_guards.py:402 and the missing previous step, which the model also gates on
    // (modeling_looped_qwen3_5.py: `rho > 0 and p >= 3 and prev_delta is not None`). rho outside
    // (0, 0.618034) is not a rail to apply but a caller error; refusing it here is the second half of
    // the check the context layer does when the knob is set.
    if (!(rho_guard > 0.0f) || rho_guard >= LOOP_RICCATI_RHO_MAX || prev_delta == nullptr ||
            pass_idx < min_pass_idx) {
        return h_cand;
    }

    GGML_ASSERT(h_prev != nullptr && h_cand != nullptr);
    GGML_ASSERT(h_prev->ne[0] == h_cand->ne[0] && h_prev->ne[1] == h_cand->ne[1] &&
                h_prev->ne[2] == h_cand->ne[2] && "riccati damping of two different-shaped states");

    const int64_t n_embd = h_prev->ne[0];
    const int64_t hc     = h_prev->ne[1] ? h_prev->ne[1] : 1;
    const int64_t ntok   = h_prev->ne[2] ? h_prev->ne[2] : 1;
    const int64_t cols   = n_embd*hc;

    // the norms are of a token's WHOLE state, not of a mean: vector_norm(dim=-1) of loop_guards.py:423
    ggml_tensor * x  = cd_group_view(ctx, cd_f32(ctx, h_prev), n_embd, hc, ntok, 0, false);
    ggml_tensor * pd = cd_group_view(ctx, cd_f32(ctx, (ggml_tensor *) prev_delta), n_embd, hc, ntok, 0, false);
    ggml_tensor * dl = ggml_sub(ctx, cd_group_view(ctx, cd_f32(ctx, h_cand), n_embd, hc, ntok, 0, false), x);

    ggml_tensor * n_prev = ggml_sqrt(ctx, ggml_add(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, pd, pd)),
                                                   cd_const(ctx, pd, 0.0f)));
    ggml_tensor * n_step = ggml_sqrt(ctx, ggml_add(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, dl, dl)),
                                                   cd_const(ctx, dl, 0.0f)));
    ggml_tensor * bound  = ggml_scale(ctx, n_prev, rho_guard);                    // max_step, :425

    // damp = where(n_prev > 1e-12, bound / max(n_step, 1e-12), 0), loop_guards.py:428-432. A zero
    // previous step therefore forces the step to zero, which is h_prev: the guard is not bypassed.
    ggml_tensor * damp = ggml_div(ctx, bound, ggml_clamp(ctx, n_step, LOOP_RICCATI_NORM_EPS, 1e30f));
    damp = ggml_mul(ctx, damp, ggml_step(ctx, ggml_sub(ctx, n_prev, cd_const(ctx, n_prev,
                     LOOP_RICCATI_NORM_EPS))));

    // scale = where(n_step > bound, damp, 1), the same line's last two statements, as 1 + g*(damp - 1)
    // with g the strict test. Only the magnitude moves, never the direction, because damp is >= 0.
    ggml_tensor * long_step = ggml_step(ctx, ggml_sub(ctx, n_step, bound));
    ggml_tensor * scale     = ggml_add(ctx, cd_const(ctx, long_step, 1.0f),
                                       ggml_mul(ctx, long_step, ggml_sub(ctx, damp, cd_const(ctx, damp, 1.0f))));

    // h_next = h_prev + step * scale (:433), back into the block's own shape and dtype
    ggml_tensor * out = ggml_add(ctx, x, ggml_mul(ctx, dl, scale));
    out = ggml_reshape_3d(ctx, out, n_embd, hc, ntok);
    if (out->type != h_prev->type) {
        out = ggml_cast(ctx, out, h_prev->type);
    }
    return out;
}

//
// The looped trunk (SPEC 2.1 to 2.4, DECISIONS "runtime LoRA", "mixer_source core_exit").
//

static const float LOOP_NORM_EPS = 1e-6f;   // loop_math.RMS_EPS, the GroupedRMSNorm default

// one row of a gate table. The file's [max_passes - 1, width], so in GGUF order ne[0] is the width
// and a row is contiguous. The loader accepted either orientation on purpose; the graph pins one
// and says so, because reading a transposed gate table would silently gate the wrong passes.
static ggml_tensor * loop_gate_row(ggml_context * ctx0, ggml_tensor * t, int row, int64_t width,
                                   const char * what) {
    GGML_ASSERT(t != nullptr && "gate row of a table the loop loader did not read");

    if (t->type != GGML_TYPE_F32 || t->ne[0] != width || row < 0 || (int64_t) row >= t->ne[1]) {
        GGML_ABORT("%s: qwen4exp_loop gate '%s' is %s [%ld, %ld] and row %d of a [rows, %ld] table "
                   "in the file's own order was expected", __func__, what, ggml_type_name(t->type),
                   (long) t->ne[0], (long) t->ne[1], row, (long) width);
    }

    return ggml_view_1d(ctx0, t, width, (size_t) row * ggml_row_size(t->type, width));
}

// effective_gates: the base vector plus the pass row plus the remainder row. The reference adds the
// rows, it does not blend them, and all three are the same width.
static ggml_tensor * loop_gate_sum(ggml_context * ctx0, ggml_tensor * base, ggml_tensor * tp,
                                   ggml_tensor * tr, int pe, int re, int64_t width, const char * what) {
    ggml_tensor * g = base;

    if (tp) {
        g = ggml_add(ctx0, g, loop_gate_row(ctx0, tp, pe, width, what));
    }
    if (tr) {
        g = ggml_add(ctx0, g, loop_gate_row(ctx0, tr, re, width, what));
    }

    return g;   // [width]
}

// a flat adapter matrix against [in, n_tokens]: the checkpoint's [rank, in] / [in, out] leaves are
// stored reversed, which is the layout mul_mat wants; the other one is read through a permute.
static ggml_tensor * loop_mm(ggml_context * ctx0, ggml_tensor * w, ggml_tensor * x, int64_t in,
                             const char * what) {
    if (w->ne[0] == in) {
        return ggml_mul_mat(ctx0, w, x);
    }
    if (w->ne[1] == in && w->ne[0] != in) {
        // a file that stored the matrix the other way round; the loader keeps no transpose flag, so
        // the width decides. ggml_cont because ggml_mul_mat refuses a transposed view.
        return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, w, 1, 0, 2, 3)), x);
    }

    GGML_ABORT("%s: qwen4exp_loop adapter '%s' is [%ld, %ld], nothing multiplies [%ld, %ld] out of it",
               __func__, what, (long) w->ne[0], (long) w->ne[1], (long) in, (long) x->ne[1]);
}

// What a block of this kind can carry at all: its attention family and its MLP family, read off the
// trunk with the same two switches the loader reads a block's sites with. A site this says no to is
// not an adapter the file happens to lack - it is a name no block of that kind has.
static bool carries_site(const llama_hparams & hparams, int il, const char * name) {
    const auto has = [name](const auto & names) {
        for (const char * sp : names) {
            if (strcmp(sp, name) == 0) {
                return true;
            }
        }
        return false;
    };

    const bool full  = !hparams.is_recr(il);
    const bool dense = hparams.is_dense_mlp(il) != 0;

    return (full  ? has(llama_model_qwen4exp::site_names::self_attn)
                  : has(llama_model_qwen4exp::site_names::linear_attn)) ||
           (dense ? has(llama_model_qwen4exp::site_names::mlp_dense)
                  : has(llama_model_qwen4exp::site_names::mlp_moe));
}

// The site a block's projection asks for. Two outcomes are legitimate: the file carries the site and
// the delta is added, or the file carries fewer sites than its block type can and the projection runs
// as the stock graph runs it. The third is not: a name no block of this kind carries means the graph
// and the loader disagree about what a site is called, and skipping the projection quietly is how
// five GDN adapters went missing, so this one names the site and stops.
static const llama_model_qwen4exp_loop::loop_lora * loop_site(
        const std::vector<llama_model_qwen4exp_loop::loop_lora> & sites,
        const llama_hparams & hparams, int il, const char * name) {
    for (const auto & s : sites) {
        if (s.subpath == name) {
            return &s;
        }
    }
    if (!carries_site(hparams, il, name)) {
        GGML_ABORT("%s: block %d is asked for adapter site '%s', which no block of its kind carries: "
                   "the graph and the loader disagree about the site's name", __func__, il, name);
    }
    return nullptr;
}

// HorizonLoRALinear.forward: h = A x, h *= 1 + pass_delta[pe] + rem_delta[re], delta = scale * B h.
// The adapter is read here, at run time, and never folded into the quantised base weight; folding
// would put a per-pass term into a tensor that every pass shares. A block without gates (the coda)
// reads gate 1, the site's pass and rem leaves are absent there.
static ggml_tensor * loop_lora_delta(ggml_context * ctx0, const llama_model_qwen4exp_loop & loop,
                                     int pe, int re, ggml_tensor * x,
                                     const llama_model_qwen4exp_loop::loop_lora & s) {
    const int64_t rank = (int64_t) loop.lora_rank;

    ggml_tensor * h = loop_mm(ctx0, s.a, x, x->ne[0], s.subpath.c_str());           // [rank, n]
    GGML_ASSERT(h->ne[0] == rank && "the LoRA A of a site does not narrow to loop.lora_rank");

    ggml_tensor * gate = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (int32_t) rank), 1.0f);
    if (s.pass) {
        gate = ggml_add(ctx0, gate, loop_gate_row(ctx0, s.pass, pe, rank, "lora.pass_delta"));
    }
    if (s.rem) {
        gate = ggml_add(ctx0, gate, loop_gate_row(ctx0, s.rem, re, rank, "lora.rem_delta"));
    }
    h = ggml_mul(ctx0, h, ggml_reshape_2d(ctx0, gate, (int32_t) rank, 1));

    ggml_tensor * d = loop_mm(ctx0, s.b, h, rank, s.subpath.c_str());               // [out, n]

    const float scale = (loop.lora_alpha > 0.0f) ? loop.lora_alpha / (float) rank : 1.0f;

    return ggml_scale(ctx0, d, scale);
}

struct llm_graph_qwen4exp_loop : public llama_model_qwen4exp::graph {
    llm_graph_qwen4exp_loop(const llama_model & m, const llm_graph_params & params);

  private:
    using loop_lora  = llama_model_qwen4exp_loop::loop_lora;
    using loop_block = llama_model_qwen4exp_loop::loop_block;
    // the checkpoint's own site names: the same declaration the loader reads a file with
    using site_names = llama_model_qwen4exp::site_names;

    // the adapter block whose sites are live while its projections build, and the gate rows its
    // per-pass terms read. nullptr between adapter-carrying blocks, which is also what keeps the
    // prelude, the first core pass and the head free of the adapter, as the reference has them.
    const std::vector<loop_lora> * sites  = nullptr;
    int                            pe     = 0;
    int                            re     = 0;

    const llama_model_qwen4exp_loop & loop;

    llm_graph_qwen4exp_loop(const llama_model & m, const llm_graph_params & params, int)
        : graph(params, graph::no_build{}), loop(static_cast<const llama_model_qwen4exp_loop &>(m)) {}

    ggml_tensor * mm(int il, const char * site, ggml_tensor * x, ggml_tensor * w) const override {
        ggml_tensor * y = graph::mm(il, site, x, w);

        const loop_lora * s = sites ? loop_site(*sites, loop.hparams, il, site) : nullptr;
        return s ? ggml_add(ctx0, y, loop_lora_delta(ctx0, loop, pe, re, x, *s)) : y;
    }

    // the fused half: the trunk keeps qkv|z and beta|alpha in one weight, and the adapter's LoRAs
    // for those sites are separate. The delta lands on the rows the caller's view selects, so the
    // fused layout costs no node and the two sites still carry their own terms.
    ggml_tensor * mm_add(int il, const char * site, ggml_tensor * x, ggml_tensor * y) const override {
        const loop_lora * s = sites ? loop_site(*sites, loop.hparams, il, site) : nullptr;
        if (!s) return y;

        ggml_tensor * d = loop_lora_delta(ctx0, loop, pe, re, x, *s);   // [out, n]
        GGML_ASSERT(d->ne[0] == y->ne[0] && d->ne[1] == y->ne[1]*y->ne[2]*y->ne[3]);
        if (ggml_n_dims(d) != ggml_n_dims(y)) {
            d = ggml_n_dims(y) == 4 ? ggml_reshape_4d(ctx0, d, y->ne[0], y->ne[1], y->ne[2], y->ne[3])
                                    : ggml_reshape_3d(ctx0, d, y->ne[0], y->ne[1], y->ne[2]);
        }
        return ggml_add(ctx0, y, d);
    }

    // The trunk's FFN with the adapter read at run time. build_ffn cannot carry a LoRA: its *_b
    // slots take a bias of the OUTPUT width, and down_proj's adapter is a function of the activation,
    // which build_ffn never hands out. So the same sequence, spelled through mm(), in the order and
    // with the ops src/llama-graph.cpp:2012 uses (swiglu_split, or the clamped form when the layer
    // has a swiglu limit). mm() adds the delta only for a block that has an adapter, so a pass that
    // runs without one builds the stock nodes.
    ggml_tensor * ffn_par(ggml_tensor * cur, int il,
                          ggml_tensor * w_up,   const char * s_up,
                          ggml_tensor * w_gate, const char * s_gate,
                          ggml_tensor * w_down, const char * s_down) {
        ggml_tensor * up   = mm(il, s_up,   cur, w_up);   cb(up,   "ffn_up",   il);
        ggml_tensor * gate = mm(il, s_gate, cur, w_gate); cb(gate, "ffn_gate", il);

        const float   limit = hparams.swiglu_clamp_shexp[il];
        constexpr float eps = 1e-6f;

        if (limit > eps) {
            up   = ggml_clamp(ctx0, up, -limit, limit);
            gate = ggml_clamp(ctx0, ggml_silu(ctx0, gate), -INFINITY, limit);
            cur  = ggml_mul(ctx0, gate, up);
            cb(cur, "ffn_swiglu_limited", il);
        }
        else {
            cur = ggml_swiglu_split(ctx0, gate, up);
            cb(cur, "ffn_swiglu", il);
        }

        ggml_tensor * out = mm(il, s_down, cur, w_down);
        cb(out, "ffn_down", il);
        return out;
    }

    // the FFN of a block that carries adapters: the projections run through mm(), which is where the
    // runtime LoRA lives. The router logits are handed to build_moe_ffn as probs_in (their input is
    // the block's own stream, so the delta is added there); the routed experts carry no adapter, the
    // artifact has none, so they stay untouched. A block without adapters never comes here: pass 0
    // and T=1 call build_layer_ffn, which is the stock node sequence.
    ggml_tensor * build_layer_ffn_lora(ggml_tensor * cur, int il) {
        if (model.layers[il].ffn_gate_inp == nullptr) {
            GGML_ASSERT(model.layers[il].ffn_up != nullptr && model.layers[il].ffn_gate != nullptr &&
                    model.layers[il].ffn_down != nullptr && "dense MLP tensors missing");

            return ffn_par(cur, il,
                model.layers[il].ffn_up,   site_names::mlp_up,
                model.layers[il].ffn_gate, site_names::mlp_gate,
                model.layers[il].ffn_down, site_names::mlp_down);
        }

        ggml_tensor * probs_in = nullptr;
        if (const loop_lora * r = loop_site(*sites, loop.hparams, il, site_names::moe_gate)) {
            probs_in = build_lora_mm(model.layers[il].ffn_gate_inp, cur);   // [n_expert, n_tokens]
            if (hparams.expert_router_f32) {
                ggml_prec_set_acc(probs_in, GGML_PREC_F32);
            }
            probs_in = ggml_add(ctx0, probs_in, loop_lora_delta(ctx0, loop, pe, re, cur, *r));
            cb(probs_in, "ffn_moe_logits", il);
        }

        ggml_tensor * moe_out = build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            probs_in, model.layers[il].ffn_gate_up_exps);
        cb(moe_out, "ffn_moe_out", il);

        if (model.layers[il].ffn_up_shexp != nullptr) {
            ggml_tensor * ffn_shexp = ffn_par(cur, il,
                model.layers[il].ffn_up_shexp,   site_names::moe_up_proj,
                model.layers[il].ffn_gate_shexp, site_names::moe_gate_proj,
                model.layers[il].ffn_down_shexp, site_names::moe_down_proj);
            cb(ffn_shexp, "ffn_shexp", il);

            // the shared-expert gate is not adapted in the artifact: one sigmoid, as the stock graph
            ggml_tensor * shared_gate = ggml_sigmoid(ctx0,
                    build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur));
            cb(shared_gate, "shared_expert_gate_sigmoid", il);

            ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
            cb(ffn_shexp, "ffn_shexp_gated", il);

            moe_out = ggml_add(ctx0, moe_out, ffn_shexp);
        }

        cb(moe_out, "ffn_out", il);
        return moe_out;
    }

    // FourStreamWorkspaceEntry.forward with s_hat_mode = mul_ref_rms and delta_rms_match off:
    //   out = af + tanh(gs) * (s_hat - af) + gm * delta
    // af is the anchor (the state that entered the core), s_prev the previous pass's exit, and
    // delta runs over concat[norm_s(s_prev) ; norm_a(af)] with the streams flattened in order.
    ggml_tensor * build_entry(ggml_tensor * af4, ggml_tensor * sf4, int pe_, int re_,
                              int64_t n_embd, int64_t hc) {

        const int64_t P = n_embd * hc;
        const int64_t n = af4->ne[2];
        const auto &  w = loop.ws;

        ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, af4, LOOP_NORM_EPS),
                ggml_reshape_3d(ctx0, w.norm_a, n_embd, hc, 1));
        ggml_tensor * ns = ggml_mul(ctx0, ggml_rms_norm(ctx0, sf4, LOOP_NORM_EPS),
                ggml_reshape_3d(ctx0, w.norm_s, n_embd, hc, 1));
        // s_hat = norm_s(s_prev) * rms(af), the anchor's own scale per stream (mul_ref_rms)
        ggml_tensor * eps = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), LOOP_NORM_EPS);
        ggml_tensor * s_hat = ggml_mul(ctx0, ns,
                ggml_sqrt(ctx0, ggml_add(ctx0, ggml_mean(ctx0, ggml_mul(ctx0, af4, af4)), eps)));

        ggml_tensor * cat = ggml_concat(ctx0, ggml_reshape_2d(ctx0, ns, P, n),
                                        ggml_reshape_2d(ctx0, na, P, n), 0);
        // the entry's low-rank delta over the concatenated streams, [all ns | all na] in the order
        // loop_math.workspace_entry builds the vector
        ggml_tensor * d = ggml_reshape_3d(ctx0,
                loop_mm(ctx0, w.entry_b,
                    loop_mm(ctx0, w.entry_a, cat, 2 * P, "workspace_entry.entry_a"),
                    (int64_t) loop.entry_rank, "workspace_entry.entry_b"), n_embd, hc, n);

        ggml_tensor * gs = ggml_reshape_3d(ctx0,
                loop_gate_sum(ctx0, w.g_state_base, w.g_state_pass, w.g_state_rem,
                              pe_, re_, P, "workspace_entry.g_state"), n_embd, hc, 1);
        ggml_tensor * gm = ggml_reshape_3d(ctx0,
                loop_gate_sum(ctx0, w.g_mix_base, w.g_mix_pass, w.g_mix_rem,
                              pe_, re_, P, "workspace_entry.g_mix"), n_embd, hc, 1);

        // tanh(0) * (s_hat - af) and 0 * delta are both exact zeros, so a file with empty gates
        // returns the anchor unchanged, which is the reference's own short-circuit
        ggml_tensor * out = ggml_add(ctx0, af4, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, af4),
                    ggml_tanh(ctx0, gs)));
        out = ggml_add(ctx0, out, ggml_mul(ctx0, d, gm));

        cb(out, "loop_entry", -1);
        return out;
    }

    // GroupedCrossPassMixer.forward, delta_rms_match off: out = x + dk*x + g*delta, where delta runs
    // over the normalised state of the previous pass. m_prev is that pass's core exit, which is what
    // mixer_source = core_exit names; the mixer sits before each core block, at every core block.
    ggml_tensor * build_mixer(const loop_block & lb, ggml_tensor * x4, ggml_tensor * m4,
                              int pe_, int re_, int64_t n_embd, int64_t hc) {

        const int64_t P = n_embd * hc;
        const int64_t n = x4->ne[2];

        ggml_tensor * u = ggml_mul(ctx0, ggml_rms_norm(ctx0, m4, LOOP_NORM_EPS),
                ggml_reshape_3d(ctx0, lb.mix_norm, n_embd, hc, 1));
        ggml_tensor * d = ggml_reshape_3d(ctx0,
                loop_mm(ctx0, lb.mix_b,
                    loop_mm(ctx0, lb.mix_a, ggml_reshape_2d(ctx0, u, P, n), P, "mixer.mix_a"),
                    (int64_t) loop.mixer_rank, "mixer.mix_b"), n_embd, hc, n);

        ggml_tensor * g = ggml_reshape_3d(ctx0,
                loop_gate_sum(ctx0, lb.gamma, lb.gamma_p, lb.gamma_r, pe_, re_, P, "mixer.gamma"),
                n_embd, hc, 1);
        ggml_tensor * dk = ggml_reshape_3d(ctx0,
                loop_gate_sum(ctx0, lb.delta_k, lb.dkappa_p, lb.dkappa_r, pe_, re_, P, "mixer.delta_kappa"),
                n_embd, hc, 1);

        ggml_tensor * out = ggml_add(ctx0, ggml_add(ctx0, x4, ggml_mul(ctx0, x4, dk)),
                                     ggml_mul(ctx0, d, g));
        cb(out, "loop_mixer", -1);
        return out;
    }
};

llm_graph_qwen4exp_loop::llm_graph_qwen4exp_loop(const llama_model & m, const llm_graph_params & params)
    : llm_graph_qwen4exp_loop(m, params, 0) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t n_embd = hparams.n_embd;
    const int64_t n_tok  = ubatch.n_tokens;

    const uint32_t T  = params.cparams.loop_passes;
    const uint32_t nc = loop.core_end - loop.core_start;

    // LoopCD's four knobs are the artifact's (SPEC 3): what the cross-pass term weighs, which core exit
    // it reads as its reference, over what extent the rms match runs, and whether it runs at all. The
    // two numerical rails are the context's, not the file's, and 0 on either means the rail is not
    // built. The shipped sidecar sets cd_omega 0.0, so on the artifact none of this moves a bit.
    const float cd_omega    = hparams.loop_cd_omega;
    const int   cd_ref_mode = hparams.loop_cd_ref;
    const int   cd_rms_mode = hparams.loop_cd_rms_mode;
    const bool  cd_rms_match = hparams.loop_cd_rms_match;
    const float cd_thresh   = params.cparams.loop_cd_outlier_thresh;
    const float rho_guard   = params.cparams.loop_riccati_rho_guard;

    GGML_ASSERT(T > 1 && "one pass is the stock graph, see llama_model_qwen4exp_loop::build_arch_graph");
    GGML_ASSERT(T <= loop.n_passes && "the context asks for more passes than the slot space reserves");
    GGML_ASSERT((int64_t) hparams.n_embd_out() == n_embd * hc && "the HC stream is not hc-wide");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid();

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        ggml_build_forward_expand(gf, ple_emb);
    }

    // the trunk's caches, the embeddings and the positions are built once for the whole loop: a pass
    // is extra compute on the same tokens, not extra tokens (R7). The slot a pass runs in is what
    // separates its recurrent state and its KV rows, see llama_model_qwen4exp_loop::layer_phys.
    llama_model_qwen4exp::llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tok), n_embd, hc, n_tok, 1);
    cb(res_hc, "hc_init", -1);
    ggml_build_forward_expand(gf, res_hc);

    // gate rows: the tables carry max_passes - 1 of them, and the reference clamps the index of a
    // pass longer than it was trained at to the last row it has (clamp_pass_slot). The further cap
    // by max_trained_passes - 2 is not in the GGUF; for the shipped file it is 7 and does not bind.
    int cap = (int) (loop.n_passes_max - 1);
    if (loop.ws.g_state_pass) {
        cap = (int) loop.ws.g_state_pass->ne[1] - 1;
    }
    GGML_ASSERT(cap >= 0 && "loop.max_passes is below the single pass the trunk always runs");

    // one block of the trunk. sites == nullptr is the stock body bit for bit; a block with sites is
    // the same body with the adapter read at run time, at the pass row pe and the remainder row re.
    // ple == false keeps the n-gram table out of the graph: it enters the stream once, in the pass
    // that first runs the layer (model.py injects it at pass 0 and every later pass reads the stream
    // that already carries it). A further pass reuses the same physical weights, so re-injecting
    // would add the table once per pass.
    auto block = [&](int il, ggml_tensor * r, const std::vector<loop_lora> * s, int pe_, int re_,
                     bool crop, bool ple = true) -> ggml_tensor * {
        sites = s;
        pe    = pe_;
        re    = re_;

        res->t_layer_inp[il] = r;

        if (ple && hparams.is_ple(il)) {
            r = build_ple(inp->get_recr(), ple_emb, r, il);
        }

        hc_mix attn_mix = build_hc_mix(r,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (crop) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            if (attn_mix.inject) {
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);
            }

            r = ggml_reshape_2d(ctx0, r, n_embd*hc, r->ne[2]);
            r = ggml_get_rows(ctx0, r, inp_out_ids);
            r = ggml_reshape_3d(ctx0, r, n_embd, hc, r->ne[1]);
        }

        r = build_hc_combine(r, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(r,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = s ? build_layer_ffn_lora(cur, il) : build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        r = build_hc_combine(r, cur, ffn_mix.inject, il);
        cb(r, "l_last", il);

        sites = nullptr;
        return r;
    };

    // the prelude, once, without the adapter: it is the same blocks the unlooped model runs
    for (int il = 0; il < (int) loop.core_start; ++il) {
        res_hc = block(il, res_hc, nullptr, 0, 0, false);
    }

    // pass 0 is the trunk: no entry, no mixer, no adapter. The anchor is the state that enters the
    // core, which every later pass reads again (model.py feeds anchor_h to the workspace entry).
    ggml_tensor * anchor = res_hc;
    ggml_tensor * s_prev = anchor;
    for (int k = (int) loop.core_start; k < (int) loop.core_end; ++k) {
        s_prev = block(k, s_prev, nullptr, 0, 0, false);
    }

    // The core exit of pass 0 is LoopCD's "first" reference, and until the pass loop runs it is also
    // its "prev" one: at T = 2 the trunk's exit is both the first and the penultimate step, so the two
    // arms read the same tensor and cannot differ - which is what 0412's C1 asserts. m_prev trails
    // s_prev by one pass and holds the exit of pass p-2 inside the loop, the penultimate step after it.
    ggml_tensor * m0     = s_prev;
    ggml_tensor * m_prev = nullptr;

    // The trunk's own exit is the last block of the FILE, n_phys - 1. Where nothing at all sits behind
    // the core - not a coda and not a tail, which only a file with n_phys == core_end is - the stock
    // narrowing falls to the trunk exit here, after both rails have run on full-width tensors (the
    // narrowing used to be passed into every block of the last pass). Everywhere else the crop goes
    // on the last block of the walk below.
    const bool crop_last = crop_before_nextn(inp_out_ids) && loop.n_phys == (int) loop.core_end;

    for (uint32_t p = 1; p < T; ++p) {
        const int pe_ = std::min((int) p - 1, cap);
        const int re_ = std::min((int) (T - 1 - p), cap);

        ggml_tensor * x = build_entry(anchor, s_prev, pe_, re_, n_embd, hc);

        for (uint32_t k = 0; k < nc; ++k) {
            const loop_block & lb = loop.loop_layers[k];
            const int            il = loop.n_phys + ((int) p - 1) * (int) nc + (int) k;

            x = build_mixer(lb, x, s_prev, pe_, re_, n_embd, hc);
            // no crop inside the pass loop: the crop narrows the tensor to the
            // output-token rows, and s_prev, m0 and m_prev are full-width, so cropping the last block of
            // the last pass handed loop_cd_hidden and loop_riccati_damp a cropped step against
            // uncropped references and left the trunk's exit at one row for every later use. The
            // narrowing happens once, after the rails, below. ple stays off here for the reason the
            // block lambda states: a slot of the pass loop re-runs a layer whose stream already carries
            // the n-gram table from the pass that first ran it.
            x = block(il, x, &lb.loras, pe_, re_, /*crop=*/false, /*ple=*/false);
        }

        // the orbit rail, on the pass's own core exit and inside the loop: h_prev is the exit before it
        // (s_prev is not overwritten yet), prev_delta is the step between the two exits before that,
        // and the reference runs neither on pass 0 nor before pass 3 (loop_guards.py:402, and the
        // model's `rho > 0 and p >= 3 and prev_delta is not None`).
        if (rho_guard > 0.0f && (int) p >= LOOP_RICCATI_MIN_PASS && m_prev != nullptr) {
            ggml_tensor * prev_delta = ggml_sub(ctx0, s_prev, m_prev);
            x = loop_riccati_damp(ctx0, s_prev, x, prev_delta, rho_guard, (int) p,
                    LOOP_RICCATI_MIN_PASS);
        }

        m_prev = s_prev;
        s_prev = x;
    }

    // LoopCD-Hidden sits between the last core exit and the coda (SPEC 3, the reference's tap right
    // before Coda L32, modeling_looped_qwen3_5.py:1186-1193). "absent" is the arm that runs no block at
    // all, which is the yardstick C1 measures omega 0 against. T > 1 never reaches here at all - one
    // pass is the stock graph and the reference returns before its CD for a single pass (:1093) - so the
    // guard states that rather than working around it.
    if (T > 1 && cd_ref_mode != llama_hparams::LLM_LOOP_CD_REF_ABSENT) {
        ggml_tensor * rf = cd_ref_mode == llama_hparams::LLM_LOOP_CD_REF_FIRST ? m0 : m_prev;

        GGML_ASSERT(rf != nullptr && "LoopCD 'prev' with no penultimate core exit");

        s_prev = loop_cd_hidden(ctx0, s_prev, rf, cd_omega, cd_rms_mode, cd_rms_match, cd_thresh);
    }

    // With no coda behind the core, the trunk's own exit is the last block before the head, so the
    // stock narrowing belongs here and to nowhere else (it used to be passed into every
    // block of the last pass, and the exit tensor was never assigned from the passes at all, which made
    // a no-coda trunk answer with the prelude's output at every pass count). Both rails above have run
    // on full-width tensors by then, which is what their references are.
    if (crop_last) {
        ggml_tensor * f = ggml_reshape_2d(ctx0, s_prev, n_embd*hc, s_prev->ne[2]);
        f = ggml_get_rows(ctx0, f, inp_out_ids);
        s_prev = ggml_reshape_3d(ctx0, f, n_embd, hc, f->ne[1]);
    }
    res_hc = s_prev;

    // the coda and the tail run once, behind the last pass: the adapted blocks with their adapter and
    // without pass gates - a coda block has no pass_delta and no rem_delta leaves, which is what keeps
    // them out of the graph - then the rest of the trunk, unadapted, to n_phys - 1 (reference
    // model.py:804; the shipped artifact has 8 adapted coda blocks and 8 unadapted tail blocks).
    const int n_after = (int) loop.n_phys - (int) loop.core_end;
    for (int j = 0; j < n_after; ++j) {
        const int il = (int) loop.core_end + j;

        // ple on: the block lambda keeps the n-gram table out of a repeated pass because
        // the stream of the pass that first ran the layer already carries it, and every block here runs
        // exactly once - this is that first run, as the prelude's own call does. Inert for every
        // Flash-Next file: PLE sits at layer 1, inside the prelude, and the fixture asserts it (R10).
        // On the last block of the file the crop belongs here, where the stock graph narrows before
        // the head; the rails above have already seen the full-width tensors.
        const loop_block * tail_lb = j < (int) loop.n_coda ? &loop.loop_coda[j] : nullptr;
        const bool crop_this = il == (int) loop.n_phys - 1 && crop_before_nextn(inp_out_ids);

        res_hc = block(il, s_prev,
                tail_lb && !tail_lb->loras.empty() ? &tail_lb->loras : nullptr, 0, 0, crop_this);
        s_prev = res_hc;
    }

    // the MTP head reads the hc-wide residual of the LAST pass, before the final mixer, exactly
    // where the stock graph taps it (model.py: pre_mixer_stream). The drafter therefore sees the
    // looped exit and never pass 0's; nothing here reaches back to s_0.
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp_loop::build_arch_graph(const llm_graph_params & params) const {
    const uint32_t passes = params.cparams.loop_passes ? params.cparams.loop_passes : 1;

    // The graph type decides before the pass count does, as every other arch of this tree routes its
    // MTP head (qwen4exp.cpp:363, qwen35.cpp:135, deepseek2.cpp:158 - and qwen35-loop.cpp:892, the
    // twin of this function): a DECODER_MTP context is the drafter, and a drafter runs the head, not
    // the trunk. Testing passes > 1 first handed every drafter context with loop_passes > 1 the looped
    // trunk graph, which has no MTP branch, no t_h_nextn and no draft; a draft at T > 1 (the normal
    // speculative window, since the point of the drafter is to draft several tokens) then read the
    // trunk logits. The head lives behind the slot space, at layers[n_layer()] of the model's
    // numbering, and graph_mtp reads it by that index, so it gets the expanded hparams, not the
    // reduced copy the single-pass trunk builds below.
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return llama_model_qwen4exp::build_arch_graph(params);
    }

    if (passes > 1) {
        // the looped trunk: the core blocks run T times in the reserved cache slots, with the
        // workspace entry, the cross-pass mixers and the adapter read at run time. It gets the
        // expanded layer list, which is what gives the slots their weights, their per-layer rows and
        // their cache state.
        return std::make_unique<llm_graph_qwen4exp_loop>(*model, params);
    }

    // one pass is the file's trunk and nothing else: the graph gets the layer list of the unlooped
    // model, which is what makes it the stock qwen4exp graph to the bit. llm_graph_params carries a
    // copy of the hparams, so the reserved slot space - which the memory and the per-layer rows use
    // - stays in the model and the trunk walk never sees it.
    llm_graph_params p = params;
    p.n_layer_override = (uint32_t) n_phys;

    return llama_model_qwen4exp::build_arch_graph(p);
}