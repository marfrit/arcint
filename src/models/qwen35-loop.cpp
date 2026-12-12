// qwen35_loop: the loader of the looped 27B (SPEC-looped-27b.md). The arch is a dense qwen35 trunk
// with the v3 checkpoint's loop adapter in front of it: a workspace entry, one cross-pass mixer per
// core step, six LoRA sites per core and coda block. This file is the load half only - it reads the
// schema, reserves the cache slots for the pass count and builds the STOCK graph at one pass. The
// looped trunk (the passes, the mixer arithmetic, LoopCD) is the sibling package; what it needs from
// here is in the slot map, the adapter tensors and the refusal of T > 1.
//
// Prior art, evidence class `code`: the slot space, the row relocation and the pass API are the
// reviewed qwen4exp_loop loader (patches 0406..0413, src/models/qwen4exp-loop.cpp) - layer_phys and
// layer_physical are adopted with the same meaning, as is loading the trunk in the file's own
// numbering and installing the slot space afterwards. What does NOT transfer from it, because the
// base differs: there is no HyperConnection here (one stream, hc = 1), so the entry and mixer
// vectors are [n_embd] and not [hc*n_embd]; the gate tables' second axis is loop.gate_slots and not
// the retired loop.gate_rank; the adapter names are flat (SPEC 8.1) and not dotted families; the
// tensor set has no experts, no PLE and no indexer; and a foreign Flash-Next tensor is a refusal
// here rather than a skip, because in this schema it can only mean a converted file of another model.

#include "models.h"
#include "qwen35-loop.h"
#include "../loop-cd.h"

int llama_model_qwen35_loop::layer_phys(int il) const {
    return il < n_phys ? il : (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

uint32_t llama_model_qwen35_loop::n_layer_physical() const {
    return (uint32_t) n_phys + hparams.n_layer_nextn;
}

int llama_model_qwen35_loop::layer_physical(int il) const {
    // the file's numbering and the slot space differ only above the last trunk block: n_layer()
    // carries the slots, n_layer_nextn the MTP rows behind them, in both spaces
    const int rows = (int) hparams.n_layer();
    if (il < n_phys && il < rows) {
        return il;
    }
    if (il >= rows) {
        return n_phys + (il - rows);
    }
    return layer_phys(il);
}

void llama_model_qwen35_loop::load_arch_hparams(llama_model_loader & ml) {
    // the trunk first, in the file's own numbering: this is what makes the type, the SSM geometry
    // and the recurrent-row pattern come from the same code a plain qwen35 file goes through
    llama_model_qwen35::load_arch_hparams(ml);

    const auto fail = [](const std::string & msg) {
        throw std::runtime_error(format("qwen35_loop: %s", msg.c_str()));
    };

    // The schema is not optional: a qwen35_loop file whose loop keys are missing or inconsistent is
    // a broken conversion, and each refusal names the key so the fixer does not have to read this
    // file to find what it wanted. Types are the loader's business: get_key() refuses a key that is
    // there with the wrong type, and required = false here means "I will say why it is missing".
    uint32_t start = 0, end = 0, count = 0, max_passes = 0, coda_lora = 0, gs = 0;
    uint32_t m_rank = 0, l_rank = 0, t_max = 0, entry_rank_r = 0, probe = 0;
    float    alpha = 0.0f;
    // LoopCD (SPEC 4). The defaults are the vendor's own: ckpt_final carries no loop.cd_* key, and its
    // config resolves that to omega 0.15 with the thinking gate on (modeling_looped_qwen3_5.py:276) -
    // which is why an ABSENT omega is 0.15 here and not the struct's 0.0. The shipped artifact is inert
    // for a different reason: it runs at T = 2, and the T < 3 rule at the seam is what makes it so.
    float       cd_omega    = 0.15f;
    std::string cd_ref;        // empty = absent -> "prev", the reference adapter's arm
    bool        cd_thinking   = true;   // the reference reads it off the generation config, on by default
    bool        cd_rms_match  = true;   // loop_math.py's rms_match_streams, the reference's own call
    float       cd_outlier    = 0.0f;   // reserved rail (D-5), read and never wired
    float       cd_rho        = 0.0f;   // reserved rail (D-5), read and never wired

    if (!ml.get_key(LLM_KV_LOOP_START,       start,      false)) { fail("loop.start is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_END,        end,         false)) { fail("loop.end is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_COUNT,      count,       false)) { fail("loop.count is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_MAX_PASSES, max_passes,  false)) { fail("loop.max_passes is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_GATE_SLOTS, gs,          false)) { fail("loop.gate_slots is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_ENTRY_RANK, entry_rank_r, false)) { fail("loop.entry_rank is missing (loop.gate_rank is the retired Flash-Next key and is not read here)"); }
    if (!ml.get_key(LLM_KV_LOOP_MIXER_RANK, m_rank,      false)) { fail("loop.mixer_rank is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_LORA_RANK,  l_rank,      false)) { fail("loop.lora_rank is missing"); }
    if (!ml.get_key(LLM_KV_LOOP_CODA_LORA_LAYERS, coda_lora, false)) { fail("loop.coda_lora_layers is missing"); }
    ml.get_key(LLM_KV_LOOP_LORA_ALPHA, alpha, false);   // absent = the adapter's own default scale
    ml.get_key(LLM_KV_LOOP_T_MAX,      t_max, false);   // absent in v3, the served-batch cap in v3.1

    // The artifact's setting, not this build's choice: read here, handed to the graph through hparams.
    ml.get_key(LLM_KV_LOOP_CD_OMEGA,        cd_omega, false);
    ml.get_key(LLM_KV_LOOP_CD_REF,          cd_ref,   false);
    ml.get_key(LLM_KV_LOOP_CD_THINKING,     cd_thinking, false);
    ml.get_key(LLM_KV_LOOP_CD_RMS_MATCH_FLAT,  cd_rms_match, false);
    ml.get_key(LLM_KV_LOOP_CD_RMS_MATCH,       cd_rms_match, false);  // the qwen4exp converter's spelling
    // The two reserved rails (SPEC 4, D-5): read so a sidecar that carries them is understood, kept out
    // of the graph. They exist as keys and knobs only in this patch - see the commit message.
    ml.get_key(LLM_KV_LOOP_CD_OUTLIER,      cd_outlier, false);
    ml.get_key(LLM_KV_RICCATI_RHO_GUARD,    cd_rho,     false);

    // loop.varying is 0137's key: whether the weights vary per BLOCK. The 27B adapter varies per
    // PASS only, so a file that claims otherwise is not this schema. Absent is what the converter
    // writes today and means false.
    bool varying = false;
    if (ml.get_key(LLM_KV_LOOP_VARYING, varying, false) && varying) {
        fail("loop.varying is true: this arch runs one weight bank for every core pass, "
             "per-block varying weights are a different model");
    }

    // The Flash-Next generation on this same base has a key and a tensor set of its own. Reading
    // them would be worse than refusing: hc_count would say the entry vectors are 4 streams wide,
    // which no qwen35 block is. The LoopCD keys are the opposite case - they belong to a real
    // qwen35_loop artifact (omega 0.15 in ckpt_final) and to the sibling package that reads them,
    // so they are accepted here and left alone.
    if (ml.get_key(LLM_KV_LOOP_GATE_RANK, probe, false)) {
        fail("loop.gate_rank is retired: the 7-row gate axis is loop.gate_slots, "
             "the widths are loop.entry_rank, loop.mixer_rank and loop.lora_rank");
    }
    if (ml.get_key(LLM_KV_LOOP_HC_COUNT, probe, false)) {
        fail("loop.hc_count is the Flash-Next HyperConnection key; qwen35_loop has one stream");
    }

    if (!(start < end)) {
        fail(format("loop.start %u is not below loop.end %u: the core has no block", start, end));
    }
    const uint32_t n_phys_now = hparams.n_layer();
    if (!(end <= n_phys_now)) {
        fail(format("loop.end %u is past the trunk, which has %u blocks", end, n_phys_now));
    }
    if (start >= n_phys_now) {
        fail(format("loop.start %u is past the trunk, which has %u blocks", start, n_phys_now));
    }
    // SPEC 3 (the reference constructor asserts it): the core has to start on a block of the same
    // kind every pass, i.e. on the period of the full-attention interval. A core that starts off the
    // period would run GDN blocks with attention slots and the other way round, and the cache rows
    // of the reserved slots would not match the blocks that run in them.
    uint32_t interval = 4;
    ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, interval, false);
    if (interval > 1 && start % interval != 0) {
        fail(format("loop.start %u is not a multiple of the full_attention_interval %u: the core "
                    "would not start every pass on the same block kind", start, interval));
    }
    if (interval > 1 && (end - start) % interval != 0) {
        fail(format("loop.end %u minus loop.start %u is not a multiple of the "
                    "full_attention_interval %u: the core would not hold whole periods", end, start, interval));
    }
    if (count < 1) {
        fail("loop.count 0: a looped model runs at least one pass");
    }
    if (max_passes < count) {
        fail(format("loop.count %u is above loop.max_passes %u", count, max_passes));
    }
    if (gs != max_passes - 1) {
        fail(format("loop.gate_slots %u is not loop.max_passes - 1 = %u: the per-pass gates carry one "
                    "row per pass beyond the first", gs, max_passes - 1));
    }
    if (coda_lora > n_phys_now - end) {
        fail(format("loop.coda_lora_layers %u is more than the %u blocks behind loop.end %u",
                    coda_lora, n_phys_now - end, end));
    }
    if (entry_rank_r == 0 || m_rank == 0 || l_rank == 0) {
        fail("loop.entry_rank, loop.mixer_rank and loop.lora_rank must all be positive");
    }
    if (t_max != 0 && (t_max < 1 || t_max > max_passes)) {
        fail(format("loop.t_max %u is outside 1..loop.max_passes %u", t_max, max_passes));
    }

    n_phys        = (int) n_phys_now;
    core_start    = start;
    core_end      = end;
    n_coda_lora   = coda_lora;
    gate_slots    = gs;
    entry_rank    = entry_rank_r;
    mixer_rank    = m_rank;
    lora_rank     = l_rank;
    lora_alpha    = alpha;
    this->t_max   = t_max;
    n_passes_max  = max_passes;
    n_passes_file = count;

    // The reserve is the artifact's maximum unless the caller says less, because cache rows are what
    // a pass costs and a context that later asks for T passes needs T rows to exist.
    n_passes = max_passes;
    if (const char * env = getenv("LLAMA_QWEN35_LOOP_PASSES")) {
        const int want = atoi(env);
        if (want < 1 || (uint32_t) want > max_passes) {
            fail(format("LLAMA_QWEN35_LOOP_PASSES=%d is outside 1..%u", want, max_passes));
        }
        // below loop.count is allowed: the context then stops the core early, which is the same
        // lever the sibling package has for a served batch. Only the reserve is checked here.
        n_passes = (uint32_t) want;
    }

    const int n_core = (int) (end - start);
    const int n_nextn = (int) hparams.n_layer_nextn;
    n_slot = n_phys + (int) (n_passes - 1) * n_core;
    if (n_slot + n_nextn > LLAMA_MAX_LAYERS) {
        fail(format("%d cache slots for %u passes exceed the maximum of %d layers",
                    n_slot, n_passes, LLAMA_MAX_LAYERS));
    }

    // The domain of omega is the reference's (loop_math.py refuses anything outside 0..1); a value that
    // is not a number is refused rather than guessed at, because omega 0 and omega NaN are different
    // graphs and only one of them is inert.
    if (!std::isfinite(cd_omega) || cd_omega < 0.0f || cd_omega > 1.0f) {
        fail(format("loop.cd_omega %g is outside 0..1", (double) cd_omega));
    }
    // An absent key is "prev", m_{T-2} (looped_qwen38.py reads cd_ref from the adapter config, whose
    // v3 value is prev). "first" names m_0. At T = 2 the two are the same tensor, which G2 asserts.
    // Unlike 0413's loader, a string this arch does not know does not refuse the file: the reference's
    // own dispatch has an else-arm that falls back to the previous step, and a key written by a newer
    // converter (0414's "same") has to load here. It lands on prev and says so in the log.
    int cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_PREV;
    if (cd_ref.empty() || cd_ref == "prev") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_PREV;
    } else if (cd_ref == "first") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_FIRST;
    } else if (cd_ref == "absent") {
        cd_ref_mode = llama_hparams::LLM_LOOP_CD_REF_ABSENT;
    } else {
        LLAMA_LOG_WARN("%s: loop.cd_ref '%s' is not first, prev or absent - the reference's else-arm runs"
                       " it as prev\n", __func__, cd_ref.c_str());
    }
    // No rms_mode is read: this adapter is single-stream (hc = 1), so there is no per-stream extent to
    // select and SPEC 4 says so. The match rail itself is a plain bool, both spellings of the key.
    hparams.loop_cd_omega           = cd_omega;
    hparams.loop_cd_ref             = cd_ref_mode;
    hparams.loop_cd_thinking        = cd_thinking;
    hparams.loop_cd_rms_match       = cd_rms_match;
    hparams.loop_cd_outlier_thresh  = cd_outlier;
    hparams.loop_riccati_rho_guard  = cd_rho;

    hparams.loop_entry_rank = entry_rank;
    hparams.loop_mixer_rank = mixer_rank;
    hparams.loop_lora_rank  = lora_rank;

    LLAMA_LOG_INFO("%s: %d blocks + %d MTP, core [%u, %u), %u coda LoRA layers, ranks entry %u mixer "
                   "%u lora %u (alpha %g), gate_slots %u, %u passes reserved (the file runs %u of at "
                   "most %u, t_max %u), %d cache slots\n",
            __func__, n_phys, n_nextn, start, end, coda_lora, entry_rank, mixer_rank, lora_rank,
            (double) alpha, gs, n_passes, count, max_passes, t_max, n_slot);

    // The slot space is installed at the end of load_arch_tensors: until the trunk and the adapter
    // have been read in the file's own numbering, n_layer_all stays what the file says it is.
}

void llama_model_qwen35_loop::load_arch_tensors(llama_model_loader & ml) {
#undef  LLAMA_LOG
#define LLAMA_LOG(...) llama_log_internal(GGML_LOG_LEVEL_INFO, "qwen35_loop: " __VA_ARGS__)

    auto & hparams = model->hparams;
    const int n_phys   = this->n_phys;
    const int n_slot   = this->n_slot;
    const int n_nextn  = (int) hparams.n_layer_nextn;
    const int n_core   = (int) (core_end - core_start);

    const auto fail = [](const std::string & msg) {
        throw std::runtime_error(format("qwen35_loop: %s", msg.c_str()));
    };

    // every name this loader claims, so the leftovers can be judged by name at the end
    std::set<std::string> asked;

    // The trunk and the MTP block load exactly as a plain qwen35 file would: T = 1 must reach the
    // stock code with the numbering it has always seen, and the slot rows do not exist yet.
    hparams.n_layer_all = (uint32_t) (n_phys + n_nextn);

    llama_model_qwen35::load_arch_tensors(ml);

    // The adapter is typed by its own name and shape. Shapes come from the keys, not from the file:
    // an adapter whose rank axis disagrees with loop.lora_rank cannot be multiplied with the block
    // it belongs to, and the refusal says which tensor and which key disagreed.
    const auto tn_flat = [this](llm_tensor t, int bid) {
        return LLM_TN_IMPL(model->arch, t, nullptr, bid, -1);
    };

    const auto file_shape = [&](const LLM_TN_IMPL & tn, int ndim) {
        const std::string name = tn.str();
        const auto * m = ml.get_tensor_meta(name.c_str());
        if (!m) {
            fail(format("tensor '%s' is missing: the loop schema of this file is incomplete", name.c_str()));
        }
        if ((int) ggml_n_dims(m) != ndim) {
            fail(format("tensor '%s' has %d dimensions, the loop schema wants %d",
                        name.c_str(), (int) ggml_n_dims(m), ndim));
        }
        asked.insert(name);
        return m;
    };

    const auto want = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne) {
        const auto * m = file_shape(tn, (int) ne.size());
        const std::vector<int64_t> exp(ne.begin(), ne.end());
        const int nd = (int) exp.size();
        for (int i = 0; i < nd; ++i) {
            if ((int64_t) m->ne[i] != exp[i]) {
                std::string have, want_;
                for (int k = 0; k < nd; ++k) {
                    have  += (k ? "x" : "") + std::to_string(m->ne[k]);
                    want_ += (k ? "x" : "") + std::to_string(exp[k]);
                }
                fail(format("tensor '%s' is [%s], the loop schema of this file wants [%s] "
                            "(loop.entry_rank %u, loop.mixer_rank %u, loop.lora_rank %u, "
                            "loop.gate_slots %u)",
                            tn.str().c_str(), have.c_str(), want_.c_str(),
                            entry_rank, mixer_rank, lora_rank, gate_slots));
            }
        }
        return create_tensor(tn, ne, 0);
    };

    const auto vec  = [&](llm_tensor t) { return want(tn_flat(t, -1), { (int64_t) hparams.n_embd }); };
    const auto gate = [&](llm_tensor t) {
        return want(tn_flat(t, -1), { (int64_t) hparams.n_embd, (int64_t) gate_slots });
    };

    // 1. the workspace entry (SPEC 8.1, ten tensors outside the block index space)
    ws.norm_s       = vec(LLM_TENSOR_LOOP35_ENTRY_NORM_S);
    ws.norm_a       = vec(LLM_TENSOR_LOOP35_ENTRY_NORM_A);
    ws.g_state_base = vec(LLM_TENSOR_LOOP35_ENTRY_G_STATE_BASE);
    ws.g_state_pass = gate(LLM_TENSOR_LOOP35_ENTRY_G_STATE_PASS);
    ws.g_state_rem  = gate(LLM_TENSOR_LOOP35_ENTRY_G_STATE_REM);
    ws.g_mix_base   = vec(LLM_TENSOR_LOOP35_ENTRY_G_MIX_BASE);
    ws.g_mix_pass   = gate(LLM_TENSOR_LOOP35_ENTRY_G_MIX_PASS);
    ws.g_mix_rem    = gate(LLM_TENSOR_LOOP35_ENTRY_G_MIX_REM);
    // the entry reads the pair [norm_s(x) ; norm_a(x)] of the single stream, so its input is 2*n_embd
    ws.entry_a      = want(LLM_TN_IMPL(model->arch, LLM_TENSOR_LOOP35_ENTRY_A, nullptr, -1, -1),
            { 2 * (int64_t) hparams.n_embd, (int64_t) entry_rank });
    ws.entry_b      = want(LLM_TN_IMPL(model->arch, LLM_TENSOR_LOOP35_ENTRY_B, nullptr, -1, -1),
            { (int64_t) entry_rank, (int64_t) hparams.n_embd });

    // 2. one cross-pass mixer per core step, and the LoRA sites of that step
    loop_core.resize(n_core);
    loop_coda.resize((int) n_coda_lora);

    // The LoRA sites follow the block's own kind, which is what the checkpoint's
    // _plan_layer_loras does: a gated-delta-net block has qkv, ra, rb, gate, up, down (gate is the
    // checkpoint's out_proj, the engine's ssm_out); a full-attention block has q, k, v, o, up, down.
    // The widths below are the engine's, from the same arithmetic qwen35.cpp uses to create the
    // block's tensors - the file's trunk tensor is not consulted, because an attention block may
    // carry a fused attn_qkv while the adapter stays per projection.
    const int64_t H      = hparams.n_embd;
    const int64_t dstate = hparams.ssm_d_state;
    const int64_t value_dim = dstate * hparams.ssm_dt_rank;
    const int64_t key_dim   = dstate * hparams.ssm_n_group;
    const int64_t conv_dim  = 2 * key_dim + value_dim;
    const int64_t nvh       = hparams.ssm_dt_rank;

    struct Site { std::string name; int64_t d_in; int64_t d_out; };

    const auto sites = [&](int il, bool recr) {
        const int64_t ff = hparams.n_ff(il) ? hparams.n_ff(il) : hparams.n_ff();
        std::vector<Site> s;
        if (recr) {
            s.push_back({ "qkv",  H,       conv_dim });
            s.push_back({ "ra",   H,       nvh });
            s.push_back({ "rb",   H,       nvh });
            s.push_back({ "gate", value_dim, H });
            s.push_back({ "up",   H,       ff });
            s.push_back({ "down", ff,      H });
        } else {
            const int64_t wq = (int64_t) hparams.n_embd_head_k(il) * hparams.n_head(il) * 2;
            const int64_t wo = (int64_t) hparams.n_embd_head_k(il) * hparams.n_head(il);
            s.push_back({ "q", H, wq });
            s.push_back({ "k", H, hparams.n_embd_k_gqa(il) });
            s.push_back({ "v", H, hparams.n_embd_v_gqa(il) });
            s.push_back({ "o", wo, H });
            s.push_back({ "up",   H,  ff });
            s.push_back({ "down", ff, H });
        }
        return s;
    };

    // leaf is one of a, b, pass, rem: the two gates exist only in the core, and a name that is not
    // one of these is a bug here, not a file problem - so it asserts instead of silently loading a
    // neighbour's tensor.
    const auto lora_id = [](const std::string & site, const char * leaf) {
        struct ids { llm_tensor a, b, pass, rem; };
        static const std::map<std::string, ids> by_site = {
            { "qkv",             { LLM_TENSOR_LOOP35_LORA_QKV_A, LLM_TENSOR_LOOP35_LORA_QKV_B, LLM_TENSOR_LOOP35_LORA_QKV_PASS, LLM_TENSOR_LOOP35_LORA_QKV_REM } },
            { "ra",             { LLM_TENSOR_LOOP35_LORA_RA_A, LLM_TENSOR_LOOP35_LORA_RA_B, LLM_TENSOR_LOOP35_LORA_RA_PASS, LLM_TENSOR_LOOP35_LORA_RA_REM } },
            { "rb",             { LLM_TENSOR_LOOP35_LORA_RB_A, LLM_TENSOR_LOOP35_LORA_RB_B, LLM_TENSOR_LOOP35_LORA_RB_PASS, LLM_TENSOR_LOOP35_LORA_RB_REM } },
            { "gate",             { LLM_TENSOR_LOOP35_LORA_GATE_A, LLM_TENSOR_LOOP35_LORA_GATE_B, LLM_TENSOR_LOOP35_LORA_GATE_PASS, LLM_TENSOR_LOOP35_LORA_GATE_REM } },
            { "up",             { LLM_TENSOR_LOOP35_LORA_UP_A, LLM_TENSOR_LOOP35_LORA_UP_B, LLM_TENSOR_LOOP35_LORA_UP_PASS, LLM_TENSOR_LOOP35_LORA_UP_REM } },
            { "down",             { LLM_TENSOR_LOOP35_LORA_DOWN_A, LLM_TENSOR_LOOP35_LORA_DOWN_B, LLM_TENSOR_LOOP35_LORA_DOWN_PASS, LLM_TENSOR_LOOP35_LORA_DOWN_REM } },
            { "q",             { LLM_TENSOR_LOOP35_LORA_Q_A, LLM_TENSOR_LOOP35_LORA_Q_B, LLM_TENSOR_LOOP35_LORA_Q_PASS, LLM_TENSOR_LOOP35_LORA_Q_REM } },
            { "k",             { LLM_TENSOR_LOOP35_LORA_K_A, LLM_TENSOR_LOOP35_LORA_K_B, LLM_TENSOR_LOOP35_LORA_K_PASS, LLM_TENSOR_LOOP35_LORA_K_REM } },
            { "v",             { LLM_TENSOR_LOOP35_LORA_V_A, LLM_TENSOR_LOOP35_LORA_V_B, LLM_TENSOR_LOOP35_LORA_V_PASS, LLM_TENSOR_LOOP35_LORA_V_REM } },
            { "o",             { LLM_TENSOR_LOOP35_LORA_O_A, LLM_TENSOR_LOOP35_LORA_O_B, LLM_TENSOR_LOOP35_LORA_O_PASS, LLM_TENSOR_LOOP35_LORA_O_REM } },
        };
        const auto it = by_site.find(site);
        GGML_ASSERT(it != by_site.end());
        if (!strcmp(leaf, "a"))    { return it->second.a; }
        if (!strcmp(leaf, "b"))    { return it->second.b; }
        if (!strcmp(leaf, "pass")) { return it->second.pass; }
        if (!strcmp(leaf, "rem"))  { return it->second.rem; }
        GGML_ASSERT(false);
    };

    const auto mix_id = [](const char * leaf) {
        static const std::map<std::string, llm_tensor> by_leaf = {
            { "norm",        LLM_TENSOR_LOOP35_MIX_NORM },
            { "gamma",       LLM_TENSOR_LOOP35_MIX_GAMMA },
            { "delta_kappa", LLM_TENSOR_LOOP35_MIX_DELTA_KAPPA },
            { "gamma_pass",  LLM_TENSOR_LOOP35_MIX_GAMMA_PASS },
            { "gamma_rem",   LLM_TENSOR_LOOP35_MIX_GAMMA_REM },
            { "dkappa_pass", LLM_TENSOR_LOOP35_MIX_DKAPPA_PASS },
            { "dkappa_rem",  LLM_TENSOR_LOOP35_MIX_DKAPPA_REM },
            { "a",           LLM_TENSOR_LOOP35_MIX_A },
            { "b",           LLM_TENSOR_LOOP35_MIX_B },
        };
        return by_leaf.at(leaf);
    };

    const auto load_loras = [&](loop_block & lb, int il, bool recr, bool gates) {
        const int64_t R = (int64_t) lora_rank;
        for (const auto & s : sites(il, recr)) {
            loop_lora lo;
            lo.site = s.name;
            lo.a = want(tn_flat(lora_id(s.name, "a"), il), { s.d_in, R });
            lo.b = want(tn_flat(lora_id(s.name, "b"), il), { R, s.d_out });
            if (gates) {
                lo.pass = want(tn_flat(lora_id(s.name, "pass"), il), { R, (int64_t) gate_slots });
                lo.rem  = want(tn_flat(lora_id(s.name, "rem"),  il), { R, (int64_t) gate_slots });
            }
            lb.loras.push_back(std::move(lo));
        }
    };

    const auto load_mixer = [&](loop_block & lb, int il) {
        const int64_t MK = (int64_t) mixer_rank;
        lb.mix_norm = want(tn_flat(mix_id("norm"), il),        { H });
        lb.gamma    = want(tn_flat(mix_id("gamma"), il),       { H });
        lb.delta_k  = want(tn_flat(mix_id("delta_kappa"), il), { H });
        lb.gamma_p  = want(tn_flat(mix_id("gamma_pass"), il),  { H, (int64_t) gate_slots });
        lb.gamma_r  = want(tn_flat(mix_id("gamma_rem"), il),   { H, (int64_t) gate_slots });
        lb.dkappa_p = want(tn_flat(mix_id("dkappa_pass"), il), { H, (int64_t) gate_slots });
        lb.dkappa_r = want(tn_flat(mix_id("dkappa_rem"), il),  { H, (int64_t) gate_slots });
        lb.mix_a    = want(tn_flat(mix_id("a"), il),           { H, MK });
        lb.mix_b    = want(tn_flat(mix_id("b"), il),           { MK, H });
    };

    for (int n = 0; n < n_core; ++n) {
        const int il = (int) core_start + n;
            load_mixer(loop_core[n], il);
        load_loras(loop_core[n], il, hparams.is_recr(il), /* gates */ true);
    }
    for (int n = 0; n < (int) n_coda_lora; ++n) {
        const int il = (int) core_end + n;
            // the coda has no mixer and no per-pass gates: it runs once, after the last core pass
        load_loras(loop_coda[n], il, hparams.is_recr(il), /* gates */ false);
    }

    // 3. the leftovers. A name that is neither trunk, nor adapter, nor this arch's schema is a
    // foreign file, and skipping it would let a Flash-Next adapter load as a 27B one.
    for (const auto & w : ml.weights_map) {
        const std::string & name = w.first;
        if (asked.count(name)) {
            continue;
        }
        const auto has = [&](const char * sub) { return name.find(sub) != std::string::npos; };
        if (has("dflash_bridges")) {
            fail(format("tensor '%s' is Flash-Next's dflash bridge: qwen35_loop has no bridge, "
                        "the entry reads the trunk's own hidden state", name.c_str()));
        }
        if (has("hyper") || has("alpha_rstd")) {
            fail(format("tensor '%s' is a HyperConnection tensor: qwen35 runs one stream (hc = 1)",
                        name.c_str()));
        }
        if (has("mixer_phi")) {
            fail(format("tensor '%s' is a Flash-Next mixer_phi tensor: the 27B mixer is the nine "
                        "loop_mix_* tensors of SPEC 8.1", name.c_str()));
        }
        if (has("loop_lora") || has("loop_mixer") || has("loop.workspace_entry") || has(".loop_")) {
            fail(format("tensor '%s' is a loop tensor of another schema: qwen35_loop reads the flat "
                        "names of SPEC 8.1 (loop_entry_*, blk.N.loop_mix_*, blk.N.lora_<site>_*)",
                        name.c_str()));
        }
    }

    // 4. the slot space. Every slot row carries the row flags of the block it shares its weights
    // with, so the recurrent memory sizes a slot like that block; the MTP row moves behind the slots.
    // The whole per-layer row moves, not only is_recr_impl: qwen35 fills n_head_arr, n_head_kv_arr,
    // n_ff_arr and the flags for the file's rows only, so a slot that copied just the recurrent flag
    // would report zero heads and the KV cache would size it narrow (measured: 0.05 MiB against the
    // 0.16 MiB of a dense 40-row file). Row fields a dense qwen35 never sets - n_expert_used,
    // is_indexer_full, is_ple, dsv4_compress_ratio, deepstack_mapping - are left out of the snapshot
    // for that reason; they read back as their defaults in both spaces.
    struct row {
        uint32_t n_head, n_head_kv, n_ff, n_ff_exp;
        uint32_t rope_pattern;
        uint32_t is_swa, is_recr, is_mlp_only, is_dense_mlp;
        float    xielu_alpha_n, xielu_alpha_p, xielu_beta, xielu_eps;
        float    swiglu_clamp_exp, swiglu_clamp_shexp;
    };

    const auto get_row = [&](int il) {
        return row {
            hparams.n_head_arr[il],   hparams.n_head_kv_arr[il],
            hparams.n_ff_arr[il],     hparams.n_ff_exp_arr[il],
            hparams.rope_pattern[il],
            hparams.is_swa_impl[il],  hparams.is_recr_impl[il],
            hparams.is_mlp_only_impl[il], hparams.is_dense_mlp_impl[il],
            hparams.xielu_alpha_n[il], hparams.xielu_alpha_p[il],
            hparams.xielu_beta[il],    hparams.xielu_eps[il],
            hparams.swiglu_clamp_exp[il], hparams.swiglu_clamp_shexp[il],
        };
    };

    const auto set_row = [&](int il, const row & r) {
        hparams.n_head_arr[il]        = r.n_head;
        hparams.n_head_kv_arr[il]     = r.n_head_kv;
        hparams.n_ff_arr[il]          = r.n_ff;
        hparams.n_ff_exp_arr[il]      = r.n_ff_exp;
        hparams.rope_pattern[il]      = r.rope_pattern;
        hparams.is_swa_impl[il]       = r.is_swa;
        hparams.is_recr_impl[il]      = r.is_recr;
        hparams.is_mlp_only_impl[il]  = r.is_mlp_only;
        hparams.is_dense_mlp_impl[il] = r.is_dense_mlp;
        hparams.xielu_alpha_n[il]     = r.xielu_alpha_n;
        hparams.xielu_alpha_p[il]     = r.xielu_alpha_p;
        hparams.xielu_beta[il]        = r.xielu_beta;
        hparams.xielu_eps[il]         = r.xielu_eps;
        hparams.swiglu_clamp_exp[il]  = r.swiglu_clamp_exp;
        hparams.swiglu_clamp_shexp[il] = r.swiglu_clamp_shexp;
    };

    layers.resize(n_slot + n_nextn);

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

    // the MTP block's tensors move with it; the slots alias their block in post_arch_tensors().
    // Only when the row space actually grows: at one reserved pass source and destination are the
    // same row and a self-move would leave the llama_layer's own vectors empty, which is what made
    // graph_mtp abort on "MTP block missing nextn.eh_proj" (SPEC 6, R7).
    if (n_slot > n_phys) {
        std::vector<llama_layer> mtp_layer;
        for (int k = 0; k < n_nextn; ++k) {
            mtp_layer.push_back(std::move(layers[n_phys + k]));
        }
        for (int k = 0; k < n_nextn; ++k) {
            layers[n_slot + k] = std::move(mtp_layer[k]);
        }
    }

    hparams.n_layer_all = (uint32_t) (n_slot + n_nextn);

    LLAMA_LOG("%d trunk rows + %d slot rows of core [%d, %d) + %d MTP rows, %d adapter tensors\n",
            n_phys, n_slot - n_phys, (int) core_start, (int) core_end, n_nextn,
            (int) asked.size());
}

void llama_model_qwen35_loop::post_arch_tensors(llama_model_loader & ml) {
    llama_model_qwen35::post_arch_tensors(ml);

    // a slot is a cache row with its block's weights, not a copy of them: the layer struct points at
    // the same tensors, so the trunk's weight bytes stay n_phys blocks wide
    for (int il = n_phys; il < n_slot; ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

// ---------------------------------------------------------------------------
// The looped trunk (SPEC 3.3, 3.4, 3.5; R3, R5, R7, R8).
//
// The pass structure is the reference driver's, line for line
// (ref/loopedqwen/looped_qwen38.py:1413-1467 forward, :1226-1268 _run_core_pass,
// :596-625 LoopStep.__call__); the arithmetic of the three modules is 0417's
// exported functions, so this graph adds no formula of its own. Evidence class:
// code (the reference file, read here) + paper (SPEC 3.3/3.4).
//
//   prelude [0, core_start)          once, unadapted                     -> anchor
//   pass 0  [core_start, core_end)   the file's own rows, LoRA OFF      -> m_prev
//   pass p  1..T-1                   entry(anchor, m_prev) once, then for
//                                    every core block: mixer, then the block
//                                    in slot row n_phys+(p-1)*n_core+k,
//                                    LoRA ON with (pe, re) = (p-1, T-1-p)
//   coda    [core_end, core_end+n_coda_lora)  once, LoRA ON iff T > 1,
//                                    and these sites carry no pass gates
//   tail    [core_end+n_coda_lora, n_phys)    once, unadapted
//   head    the stock final norm, cls and LM head, node for node
//
// anchor never moves and m_prev is the previous pass's exit, so every pass after
// the first reads the same anchor and its own predecessor (:1431, :1441-1443).
// Pass 0 has no mixer and no entry, which is what makes T = 1 the unlooped model;
// that case never reaches this class at all - build_arch_graph keeps handing it to
// llama_model_qwen35::graph so the node sequence, not only the result, stays stock.
//
// Positions come from the batch and do not advance between passes (SPEC 3.5): the
// graph builds one inp_pos, one mask set and one hybrid input, and every pass is
// walked with them, so an extra pass differs from pass 0 only in weights, in the
// adapter and in the cache rows it addresses. Masks are per block kind as today:
// is_recr(il) picks the recurrent input, the other blocks the KV input, exactly as
// the stock walk does.
//
// The drafter's tap is the value the LAST core pass hands to the coda, carried
// through the coda and the final norm by the stock tail: res->t_h_nextn, which is
// what llama_context copies into the nextn block's "mtp_h_input". At T = 1 that is
// the stock tap; at T > 1 pass 0's exit is buried under the later passes and cannot
// reach the head (R7). 0422 inserts LoopCD between the last pass and the coda,
// at the seam below, and the tap follows it without a change here.
struct llm_graph_qwen35_loop : public llama_model_qwen35::graph {
    using loop_block = llama_model_qwen35_loop::loop_block;
    using loop_lora  = llama_model_qwen35_loop::loop_lora;

    const llama_model_qwen35_loop & lp;

    // the block the projection seam is building right now: its sites, and the gate
    // column indices of the pass it belongs to. sites == nullptr means no adapter,
    // which is pass 0, the prelude and the unadapted tail.
    // mutable because the seam (mm, proj_site) is const: it has to be, to override the base's
    // const virtuals, and the walk sets these before each block.
    mutable const std::vector<loop_lora> * sites = nullptr;
    mutable int pe = 0;
    mutable int re = 0;

    // the last column any gate table can be indexed with; SPEC 3.4's cap
    int gate_cap = 0;

    llm_graph_qwen35_loop(const llama_model & m, const llm_graph_params & params)
        : graph(params, graph::no_build{}), lp(static_cast<const llama_model_qwen35_loop &>(m)) {
        run(params);
    }

    static const loop_lora * find_site(const std::vector<loop_lora> & s, const char * name) {
        for (const loop_lora & l : s) {
            if (l.site == name && l.a && l.b) {
                return &l;
            }
        }
        return nullptr;
    }

    int col(int i) const {
        return i < 0 ? 0 : (i > gate_cap ? gate_cap : i);
    }

    ggml_tensor * lora_delta(const loop_lora & s, ggml_tensor * x) const {
        return qwen35_loop_lora_delta(ctx0, x, s.a, s.b, s.pass, s.rem, col(pe), col(re),
                                      (int) lp.lora_rank,
                                      lp.lora_rank > 0 ? lp.lora_alpha / (float) lp.lora_rank : 1.0f,
                                      s.site.c_str());
    }

    // y = W x + scale * B(gate * (A x)) at a live site; the base's node sequence otherwise
    // (SPEC 10 R8: the gate multiplies the low-rank branch, never the quantised base weight).
    ggml_tensor * mm(int il, const char * site, ggml_tensor * x,
                    ggml_tensor * w) const override {
        ggml_tensor * y = graph::mm(il, site, x, w);
        const loop_lora * s = sites ? find_site(*sites, site) : nullptr;
        return s ? ggml_add(ctx0, y, lora_delta(*s, x)) : y;
    }

    // the fused half too: the trunk keeps qkv|z and beta|alpha in one weight and the caller's
    // tensor is a view of it, so the delta is brought to the shape of that view and added there.
    // A site the block does not carry leaves the tensor as it came out.
    ggml_tensor * proj_site(int il, const char * site, ggml_tensor * x,
                            ggml_tensor * y) const override {
        const loop_lora * s = sites ? find_site(*sites, site) : nullptr;
        if (!s) return y;

        ggml_tensor * d = lora_delta(*s, x);   // [out, n]
        GGML_ASSERT(d->ne[0] == y->ne[0] && d->ne[1] == y->ne[1]*y->ne[2]*y->ne[3]);
        if (ggml_n_dims(d) != ggml_n_dims(y)) {
            d = ggml_n_dims(y) == 4 ? ggml_reshape_4d(ctx0, d, y->ne[0], y->ne[1], y->ne[2], y->ne[3])
                                    : ggml_reshape_3d(ctx0, d, y->ne[0], y->ne[1], y->ne[2]);
        }
        return ggml_add(ctx0, y, d);
    }

    // the FFN of an adapted block: up and down are sites, gate_proj is not (SPEC 8.1 -
    // in this schema "gate" names the gated-delta-net output), so the seam runs around
    // build_ffn rather than through it. With no live adapter these are the nodes
    // build_ffn(cur, ..., LLM_FFN_SILU, LLM_FFN_PAR, ...) emits.
    ggml_tensor * build_layer_ffn_lora(ggml_tensor * x, int il) const {
        const llama_layer & layer = model.layers[il];

        GGML_ASSERT(layer.ffn_gate_inp == nullptr);  // this arch has no MoE FFN

        ggml_tensor * tmp = mm(il, "up", x, layer.ffn_up);
        cb(tmp, "ffn_up", il);

        ggml_tensor * gate = build_lora_mm(layer.ffn_gate, x);
        cb(gate, "ffn_gate", il);

        ggml_tensor * cur;
        const float limit = il >= 0 ? hparams.swiglu_clamp_shexp[il] : 0.0f;
        if (limit > 1e-6f) {
            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
            cb(tmp, "ffn_up_clamped", il);
            ggml_tensor * act = ggml_silu(ctx0, gate);
            cb(act, "ffn_silu", il);
            act = ggml_clamp(ctx0, act, -INFINITY, limit);
            cb(act, "ffn_silu_clamped", il);
            cur = ggml_mul(ctx0, act, tmp);
            cb(cur, "ffn_swiglu_limited", il);
        } else {
            cur = ggml_swiglu_split(ctx0, gate, tmp);
            cb(cur, "ffn_swiglu", il);
        }

        cur = mm(il, "down", cur, layer.ffn_down);
        cb(cur, "ffn_down", il);

        return cur;
    }

    // one trunk block, the stock node sequence (qwen35.cpp:156-216) with the seam inside it
    ggml_tensor * build_block(const loop_block * lb, int il, ggml_tensor * inpL,
                              llm_graph_input_mem_hybrid * inp, ggml_tensor * inp_pos,
                              ggml_tensor * inp_out_ids, const int * sections, bool last) {
        res->t_layer_inp[il] = inpL;

        sites = lb ? &lb->loras : nullptr;

        ggml_tensor * inpSA = inpL;

        ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }

        // the stock narrowing before the last residual: it is also what carries out_ids into the
        // forward graph, so a graph that dropped it leaves that input with no buffer
        if (last && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        ggml_tensor * ffn_residual = cur;

        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        cur = sites ? build_layer_ffn_lora(attn_post_norm, il) : build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        return cur;
    }

    void run(const llm_graph_params & params) {
        const int H        = (int) hparams.n_embd;
        const int T        = (int) (params.cparams.loop_passes ? params.cparams.loop_passes : 1);
        const int core_start = (int) lp.core_start;
        const int core_end   = (int) lp.core_end;
        const int n_core     = core_end - core_start;
        const int n_phys     = lp.n_phys;

        // the gate tables of this artifact are [axis, loop.gate_slots]; the driver's cap is
        // shape[0] - 1 of the extra-pass tables (:494, :559), i.e. gate_slots - 1
        gate_cap = (int) lp.gate_slots - 1;
        if (gate_cap < 0) {
            gate_cap = 0;
        }

        std::fill(res->t_layer_inp.begin(), res->t_layer_inp.end(), nullptr);

        auto * inp = build_inp_mem_hybrid();

        ggml_tensor * inp_pos     = build_inp_pos();
        ggml_tensor * inp_out_ids = build_inp_out_ids();

        int sections[4];
        std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

        ggml_tensor * inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);

        sites = nullptr;
        pe = re = 0;

        // prelude, once, unadapted: the blocks below core_start are not looped and have no sites
        for (int il = 0; il < core_start; ++il) {
            inpL = build_block(nullptr, il, inpL, inp, inp_pos, inp_out_ids, sections, false);   // prelude
        }
        ggml_tensor * anchor = inpL;

        // pass 0: the file's trunk rows, LoRA off (SPEC 3.3; the reference sets the core adapters
        // inactive for p = 0, looped_qwen38.py:1432-1433)
        ggml_tensor * m_prev = inpL;
        for (int k = 0; k < n_core; ++k) {
            inpL = build_block(nullptr, core_start + k, inpL, inp, inp_pos, inp_out_ids, sections, false);
        }
        m_prev = inpL;
        // m_0, the first core step's exit - LoopCD's "first" reference (SPEC 4)
        ggml_tensor * m_first = m_prev;
        // m_{T-2}: the exit of the pass before the last one. Recorded at the top of every extra pass,
        // so after the loop it holds the last pass's entry state, which is pass T-2's exit.
        ggml_tensor * m_before_last = m_prev;

        for (int p = 1; p < T; ++p) {
            m_before_last = m_prev;

            pe = p - 1;
            re = T - 1 - p;

            // the workspace entry, once per extra pass, on the anchor and the previous exit
            GGML_ASSERT(lp.ws.entry_a && lp.ws.entry_b);
            inpL = qwen35_loop_entry(ctx0, anchor, m_prev, col(pe), col(re), H,
                                     lp.ws.norm_s, lp.ws.norm_a,
                                     lp.ws.g_state_base, lp.ws.g_state_pass, lp.ws.g_state_rem,
                                     lp.ws.g_mix_base,  lp.ws.g_mix_pass,  lp.ws.g_mix_rem,
                                     lp.ws.entry_a, lp.ws.entry_b);
            cb(inpL, "loop_entry", p);

            for (int k = 0; k < n_core; ++k) {
                const loop_block & lb = lp.loop_core[k];
                const int il = n_phys + (p - 1) * n_core + k;   // the slot row of (pass p, block k)

                inpL = qwen35_loop_mixer(ctx0, inpL, m_prev, col(pe), col(re), H,
                                         lb.mix_norm, lb.gamma, lb.delta_k,
                                         lb.gamma_p, lb.gamma_r, lb.dkappa_p, lb.dkappa_r,
                                         lb.mix_a, lb.mix_b);
                cb(inpL, "loop_mixer", il);

                inpL = build_block(&lb, il, inpL, inp, inp_pos, inp_out_ids, sections, false);
            }
            m_prev = inpL;
        }

        // LoopCD at the seam (SPEC 3/4): between the last core pass's exit and the coda. Three arms
        // close it (SPEC 4): omega 0, a run of fewer than 3 passes - the vendor's own rule, which is
        // what makes the shipped 27B artifact, keyless and 2-pass, the graph without the block - and a
        // thinking gate that is off, either the file's loop.cd_thinking or this context's knob. Closed,
        // not one node is built: the block returns mf itself.
        const bool cd_thinking = params.cparams.loop_cd_thinking == LLM_LOOP_CD_THINKING_ON  ? true
                               : params.cparams.loop_cd_thinking == LLM_LOOP_CD_THINKING_OFF ? false
                               : hparams.loop_cd_thinking;
        const float cd_omega   = hparams.loop_cd_omega;
        ggml_tensor * m_ref    = hparams.loop_cd_ref == llama_hparams::LLM_LOOP_CD_REF_FIRST
            ? m_first : m_before_last;
        if (cd_omega != 0.0f && T >= 3 && cd_thinking && hparams.loop_cd_ref != llama_hparams::LLM_LOOP_CD_REF_ABSENT) {
            inpL = qwen35_loop_cd(ctx0, inpL, m_ref, cd_omega, hparams.loop_cd_rms_match);
            cb(inpL, "loop_cd", T);
        }
        m_prev = inpL;

        // coda: the first loop.coda_lora_layers blocks past core_end, adapter on because T > 1
        // (looped_qwen38.py:1452), their sites without pass gates
        pe = re = 0;
        for (int j = 0; j < (int) lp.n_coda_lora; ++j) {
            inpL = build_block(&lp.loop_coda[j], core_end + j, inpL, inp, inp_pos, inp_out_ids, sections,
                               core_end + (int) lp.n_coda_lora == n_phys && j == (int) lp.n_coda_lora - 1);
        }
        // and the rest of the trunk, unadapted
        sites = nullptr;
        for (int il = core_end + (int) lp.n_coda_lora; il < n_phys; ++il) {
            inpL = build_block(nullptr, il, inpL, inp, inp_pos, inp_out_ids, sections,
                               il == n_phys - 1);
        }

        ggml_tensor * cur = inpL;

        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

        cb(cur, "h_nextn", -1);
        res->t_h_nextn = cur;

        if (crop_after_nextn(inp_out_ids)) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }

        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        if (model.cls_out) {
            ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
            if (model.cls_out_b) {
                embd = ggml_add(ctx0, embd, model.cls_out_b);
            }
            cb(embd, "result_embd_proj", -1);
            res->t_embd = embd;
            ggml_build_forward_expand(gf, embd);
        }

        cur = build_lora_mm(model.output, cur);

        cb(cur, "result_output", -1);
        res->t_logits = cur;

        ggml_build_forward_expand(gf, cur);
    }
};

std::unique_ptr<llm_graph_context> llama_model_qwen35_loop::build_arch_graph(const llm_graph_params & params) const {
    const uint32_t passes = params.cparams.loop_passes ? params.cparams.loop_passes : 1;

    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        // the MTP head lives behind the slot space, at layers[n_layer()] of the model's numbering,
        // and graph_mtp reads it by that index. The trunk-only override below would point it at a slot.
        return llama_model_qwen35::build_arch_graph(params);
    }

    if (passes > 1) {
        // The looped trunk. It runs on the model's own row space, slots included: the cache rows a
        // pass writes are addressed by their slot index, so the hparams must carry n_slot rows and
        // the graph does not get the reduced copy the T = 1 path below builds.
        return std::make_unique<llm_graph_qwen35_loop>(*model, params);
    }

    // One pass is the file's trunk and nothing else: the graph gets the layer list of the unlooped
    // model, which is what makes the T=1 answer the stock qwen35 answer to the bit. llm_graph_params
    // carries a copy of the hparams, so the reserved slot space - which the memory and the per-layer
    // rows use - stays in the model and the trunk walk never sees it.
    llm_graph_params p = params;
    p.n_layer_override = (uint32_t) n_phys;

    // LoopCD insertion point (SPEC 8, the sibling package): between the last core pass and the first
    // coda block, i.e. at slot n_phys + (T - 2) * n_core + n_core - 1 in the expanded walk. Nothing
    // here reads the loop.cd_* keys; the seam is this function's looped branch, which is absent.
    return llama_model_qwen35::build_arch_graph(p);
}

// ---------------------------------------------------------------------------
// The adapter's math (SPEC-looped-27b.md §3.4). Declared in qwen35-loop.h.
// Ported from ref/loopedqwen/looped_qwen38.py at the lines §3.4 names; evidence
// class: code. The op order below is the reference's order, node for node, so the
// fp32 oracle in tests/test-qwen35-loop.cpp (SPEC §11 R8) compares the same
// arithmetic and not a rearrangement of it.
//
// Single stream (hc = 1): every activation is [n_embd, n_tokens], so Flash-Next's
// stream flattening (qwen4exp-loop.cpp build_entry, :1046-1070) does not transfer;
// what transfers is the shape of the formulas and the gate column indexing.
// ---------------------------------------------------------------------------

ggml_tensor * qwen35_loop_scalar(ggml_context * ctx, float v) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    return ggml_fill(ctx, t, v);
}

static void qwen35_loop_check_table(const ggml_tensor * t, int axis, const char * name) {
    if (!t) {
        GGML_ABORT("qwen35_loop: gate table %s is absent", name);
    }
    if ((int) t->ne[0] != axis || t->ne[1] < 1 || t->type != GGML_TYPE_F32) {
        GGML_ABORT("qwen35_loop: gate table %s is [%lld, %lld] %s, expected [%d, n] F32",
                   name, (long long) t->ne[0], (long long) t->ne[1], ggml_type_name(t->type), axis);
    }
}

ggml_tensor * qwen35_loop_gate_row(ggml_context * ctx, ggml_tensor * t, int axis, int col,
                                   const char * name) {
    qwen35_loop_check_table(t, axis, name);
    if (col < 0 || (int64_t) col >= t->ne[1]) {
        GGML_ABORT("qwen35_loop: gate table %s has %lld columns, pass/rem index %d is outside it "
                   "(the reserve is loop.max_passes)", name, (long long) t->ne[1], col);
    }
    // GGUF order: the axis is ne[0], so a column is a contiguous row of the table
    return ggml_view_2d(ctx, t, axis, 1, t->nb[1], (size_t) col * (size_t) t->nb[1]);
}

ggml_tensor * qwen35_loop_gate_sum(ggml_context * ctx, ggml_tensor * base,
                                   ggml_tensor * t_pass, int col_pass,
                                   ggml_tensor * t_rem, int col_rem,
                                   int axis, const char * name) {
    ggml_tensor * out;
    if (base) {
        if ((int) base->ne[0] != axis) {
            GGML_ABORT("qwen35_loop: gate base vector %s is [%lld], expected [%d]", name,
                       (long long) base->ne[0], axis);
        }
        out = ggml_reshape_2d(ctx, base, axis, 1);
    } else {
        // no base vector: the gate starts from the constant 1 on the whole axis, which is
        // what the reference's `g = 1 + kappa_p[pe] + kappa_r[re]` is (§3.4)
        out = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, axis, 1), 1.0f);
    }
    // A site without the pass/rem tables (the coda, SPEC §8.1) keeps only its base.
    if (t_pass) {
        out = ggml_add(ctx, out, qwen35_loop_gate_row(ctx, t_pass, axis, col_pass, name));
    }
    if (t_rem) {
        out = ggml_add(ctx, out, qwen35_loop_gate_row(ctx, t_rem, axis, col_rem, name));
    }
    return out;
}

// rms(x) over the feature axis, per token: [n_embd, nt] -> [1, nt], with the eps
// INSIDE the sqrt as the reference's _rms has it (:61-71).
static ggml_tensor * qwen35_loop_rms(ggml_context * ctx, ggml_tensor * x) {
    return ggml_sqrt(ctx, ggml_add(ctx, ggml_mean(ctx, ggml_mul(ctx, x, x)),
                                   qwen35_loop_scalar(ctx, QWEN35_LOOP_RMS_EPS)));
}

ggml_tensor * qwen35_loop_rms_match(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ref) {
    return ggml_mul(ctx, x, ggml_div(ctx, qwen35_loop_rms(ctx, ref), qwen35_loop_rms(ctx, x)));
}

// LoopCD-Hidden for this arch. The arithmetic is the merged Flash-Next builder (src/loop-cd.h, defined
// in qwen4exp-loop.cpp:716, 0413) called through the single-stream view the header documents; it is not
// written twice. 0421 shipped this as an identity stub so the red suite could name the seam.
ggml_tensor * qwen35_loop_cd(ggml_context * ctx, ggml_tensor * mf, ggml_tensor * rf,
                             float omega, bool rms_match) {
    // omega 0 is the builder's own early return, before any node and any cast (loop_math.py:519-520) -
    // the arm that makes an inert file bit-for-bit 0419's graph.
    if (omega == 0.0f) {
        GGML_UNUSED(ctx);
        GGML_UNUSED(rf);
        GGML_UNUSED(rms_match);
        return mf;
    }

    // hc = 1: this arch's stream is [n_embd, n_tokens], the builder's is [d, hc, n]. Handing it the
    // same memory as [d, 1, n] is the reshape the header documents - a metadata view, no node - and
    // LLAMA_LOOP_CD_RMS_GLOBAL then reduces the whole n_embd of a token, which is SPEC 3.4's _rms_match
    // extent. outlier_thresh 0 is the reserved rail's off state (D-5): the plain arithmetic.
    ggml_tensor * m3 = ggml_reshape_3d(ctx, mf, mf->ne[0], 1, mf->ne[1]);
    ggml_tensor * r3 = ggml_reshape_3d(ctx, rf, rf->ne[0], 1, rf->ne[1]);
    ggml_tensor * cd = loop_cd_hidden(ctx, m3, r3, omega, LLAMA_LOOP_CD_RMS_GLOBAL, rms_match, 0.0f);

    // back to the [n_embd, n_tokens] the coda and the MTP tap read
    return ggml_reshape_2d(ctx, cd, cd->ne[0], cd->ne[2]);
}

// RMSNorm times a 1.0-centred weight vector, the form every adapter norm in this
// artifact has (§8.1, models.h: "1.0-centred in the file", so no +1 here - the
// converter owes the file that convention).
static ggml_tensor * qwen35_loop_norm_w(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w,
                                        int H) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, QWEN35_LOOP_ADAPTER_EPS),
                    ggml_reshape_2d(ctx, w, H, 1));
}

ggml_tensor * qwen35_loop_entry(ggml_context * ctx, ggml_tensor * af, ggml_tensor * sf,
                                int pe, int re, int H,
                                ggml_tensor * norm_s, ggml_tensor * norm_a,
                                ggml_tensor * g_state_base,
                                ggml_tensor * g_state_pass, ggml_tensor * g_state_rem,
                                ggml_tensor * g_mix_base,
                                ggml_tensor * g_mix_pass, ggml_tensor * g_mix_rem,
                                ggml_tensor * entry_a, ggml_tensor * entry_b) {
    // :478-507 - out = af + tanh(gs) * (s_hat - af) + gm * delta
    ggml_tensor * na = qwen35_loop_norm_w(ctx, af, norm_a, H);
    ggml_tensor * ns = qwen35_loop_norm_w(ctx, sf, norm_s, H);
    ggml_tensor * s_hat = qwen35_loop_rms_match(ctx, ns, af);

    // concat[ns ; na] on the feature axis, entry_a [2H, r] then entry_b [r, H]
    ggml_tensor * cat = ggml_concat(ctx, ns, na, /* dim = */ 0);
    ggml_tensor * delta = ggml_mul_mat(ctx, entry_b, ggml_mul_mat(ctx, entry_a, cat));

    ggml_tensor * gs = qwen35_loop_gate_sum(ctx, g_state_base, g_state_pass, pe, g_state_rem, re,
                                           H, "loop_entry_g_state");
    ggml_tensor * gm = qwen35_loop_gate_sum(ctx, g_mix_base, g_mix_pass, pe, g_mix_rem, re,
                                           H, "loop_entry_g_mix");
    // gs is bounded by tanh, gm is NOT (SPEC §3.4)
    ggml_tensor * out = ggml_add(ctx, af, ggml_mul(ctx, ggml_sub(ctx, s_hat, af), ggml_tanh(ctx, gs)));
    return ggml_add(ctx, out, ggml_mul(ctx, delta, gm));
}

ggml_tensor * qwen35_loop_mixer(ggml_context * ctx, ggml_tensor * x, ggml_tensor * m_prev,
                                int pe, int re, int H,
                                ggml_tensor * mix_norm,
                                ggml_tensor * gamma_base, ggml_tensor * dk_base,
                                ggml_tensor * gamma_pass, ggml_tensor * gamma_rem,
                                ggml_tensor * dkappa_pass, ggml_tensor * dkappa_rem,
                                ggml_tensor * mix_a, ggml_tensor * mix_b) {
    // :545-570, single-stream form - out = x + dk * x + g * delta, u = norm(m_prev)
    ggml_tensor * u = qwen35_loop_norm_w(ctx, m_prev, mix_norm, H);
    ggml_tensor * d = ggml_mul_mat(ctx, mix_b, ggml_mul_mat(ctx, mix_a, u));
    ggml_tensor * g = qwen35_loop_gate_sum(ctx, gamma_base, gamma_pass, pe, gamma_rem, re,
                                          H, "loop_mix_gamma");
    // dk = delta_k + dkappa_p[pe] + dkappa_r[re], unbounded like g (:545-570, §3.4);
    // loop_block::delta_k is the mixer's kappa vector.
    ggml_tensor * dk = qwen35_loop_gate_sum(ctx, dk_base, dkappa_pass, pe, dkappa_rem, re,
                                           H, "loop_mix_delta_k");
    ggml_tensor * out = ggml_add(ctx, x, ggml_mul(ctx, x, dk));
    return ggml_add(ctx, out, ggml_mul(ctx, d, g));
}

ggml_tensor * qwen35_loop_lora_delta(ggml_context * ctx, ggml_tensor * x,
                                     ggml_tensor * a, ggml_tensor * b,
                                     ggml_tensor * pass_t, ggml_tensor * rem_t,
                                     int pe, int re, int rank, float scale,
                                     const char * name) {
    // §3.4: y = base(x) + scale * B(gate * (A x)), gate on the RANK axis. a is
    // [in, rank] and b is [rank, out] in GGUF order, so no transpose appears.
    if ((int) a->ne[1] != rank || (int) b->ne[0] != rank) {
        GGML_ABORT("qwen35_loop: LoRA site %s is a [%lld, %lld] b [%lld, %lld], expected rank %d",
                   name, (long long) a->ne[0], (long long) a->ne[1],
                   (long long) b->ne[0], (long long) b->ne[1], rank);
    }
    if ((int) a->ne[0] != (int) x->ne[0]) {
        GGML_ABORT("qwen35_loop: LoRA site %s takes %lld features, the activation has %lld",
                   name, (long long) a->ne[0], (long long) x->ne[0]);
    }
    ggml_tensor * h = ggml_mul_mat(ctx, a, x);                                        // [r, nt]
    ggml_tensor * gate = qwen35_loop_gate_sum(ctx, nullptr, pass_t, pe, rem_t, re, rank, name);
    h = ggml_mul(ctx, h, gate);
    ggml_tensor * d = ggml_mul_mat(ctx, b, h);                                        // [out, nt]
    return ggml_scale(ctx, d, scale);
}
