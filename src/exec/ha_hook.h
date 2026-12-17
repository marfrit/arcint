// H-A hypothesis hook: bitwise snapshot comparison for speculative decoding.
// Test-only, behind ARCINT_HA_ROUND env.
//   ARCINT_HA_ROUND=0 or unset: off
//   ARCINT_HA_ROUND=N (N>0):    fire on round N (1-indexed)
//   ARCINT_HA_ROUND=-1:         fire on every round
// Output goes to stderr as HA-* lines.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdarg>
#include <vector>

#include "llama.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

// ---- env switch -----------------------------------------------------------

static inline int ha_target_round() {
    static int v = -2;
    if (v == -2) {
        const char * e = getenv("ARCINT_HA_ROUND");
        v = (e && *e) ? atoi(e) : 0;
    }
    return v;
}

static inline bool ha_active(int round_0) {
    int t = ha_target_round();
    if (t == 0)  return false;
    if (t < 0)   return true;
    return round_0 + 1 == t;
}

// ---- digest ---------------------------------------------------------------

struct HaDig {
    uint64_t fnv;
    double   l2;
    double   maxabs;
};

static inline HaDig ha_digest(const void * data, size_t n) {
    auto p = static_cast<const uint8_t *>(data);
    uint64_t f = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { f ^= p[i]; f *= 1099511628211ULL; }
    double l2 = 0.0, mx = 0.0;
    auto fp = static_cast<const float *>(data);
    for (size_t i = 0, nf = n / sizeof(float); i < nf; ++i) {
        double v = fp[i]; l2 += v * v;
        double a = fabs(v); if (a > mx) mx = a;
    }
    return { f, sqrt(l2), mx };
}

static inline bool ha_bitwise_eq(const void * a, const void * b, size_t n) {
    return memcmp(a, b, n) == 0;
}

// outcome word of the pre-round plane check, for the HA-PRE-CHECK line and the
// check2 field of HA-RESULT; a check with no compared plane is not a pass
static inline const char * ha_pre_class(int ok, int bad) {
    if (ok + bad == 0) return "no-planes-checked";
    return bad == 0 ? "pre-round-intact" : "pre-round-CORRUPT";
}

// ---- logging --------------------------------------------------------------

__attribute__((format(printf, 1, 2)))
static inline void ha_out(const char * fmt, ...) {
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    fputc('\n', stderr);
}

// ---- recurrent memory accessor --------------------------------------------

static inline llama_memory_recurrent *
ha_recr(llama_context * ctx) {
    llama_memory_i * m = llama_get_memory(ctx);
    if (!m) return nullptr;
    auto * h = dynamic_cast<llama_memory_hybrid *>(m);
    if (h) return h->get_mem_recr();
    return dynamic_cast<llama_memory_recurrent *>(m);
}

static inline int32_t ha_find_cell(llama_memory_recurrent * rc, llama_seq_id seq) {
    for (uint32_t i = 0; i < rc->size; ++i)
        if (rc->cells[i].has_seq_id(seq)) return static_cast<int32_t>(i);
    return -1;
}

// ---- tensor row access ----------------------------------------------------
// Snapshot slot s, cell c → row (s * mem_size + c), offset * nb[1].
// Slot 0 = most recent, slot s = s tokens back.
// Token index t (0=first) → slot n_tokens-1-t.

static inline const uint8_t *
ha_row(const ggml_tensor * t, uint32_t slot, uint32_t cell, uint32_t mem_sz) {
    return static_cast<const uint8_t *>(t->data) +
           (static_cast<size_t>(slot) * mem_sz + cell) * t->nb[1];
}

// ---- serialization wrappers -----------------------------------------------

struct HaSnap {
    std::vector<uint8_t> buf;
    bool ok = false;
};

static inline HaSnap ha_save(llama_context * ctx, llama_seq_id seq) {
    HaSnap s;
    size_t n = llama_state_seq_get_size(ctx, seq);
    if (!n) return s;
    s.buf.resize(n);
    s.ok = llama_state_seq_get_data(ctx, s.buf.data(), s.buf.size(), seq) > 0;
    return s;
}

static inline bool ha_restore(llama_context * ctx, llama_seq_id seq, const HaSnap & s) {
    if (!s.ok) return false;
    return llama_state_seq_set_data(ctx, s.buf.data(), s.buf.size(), seq) > 0;
}

// ---- saved round context --------------------------------------------------

struct HaPreRoundDig { uint32_t il; char kind; uint32_t slot; uint64_t fnv; };

struct HaRound {
    bool armed = false;
    HaSnap s0;
    int    id_last = -1;
    int    pos0    = 0;
    int    seq     = 0;
    int    req     = 0;
    int    round   = 0;
    std::vector<int> draft;
    std::vector<HaPreRoundDig> pre_digs;
};

// ---- step 1: save S0 before the round -------------------------------------

static inline void ha_before_round(HaRound & r, llama_context * ctx,
                                   llama_seq_id seq, int round_0, int req_id,
                                   int id_last_tok, int pos0_val) {
    if (!ha_active(round_0)) { r.armed = false; return; }
    r.armed   = true;
    r.s0      = ha_save(ctx, seq);
    r.id_last = id_last_tok;
    r.pos0    = pos0_val;
    r.seq     = seq;
    r.req     = req_id;
    r.round   = round_0;
    r.pre_digs.clear();
    ha_out("HA-ARM round=%d req=%d seq=%d pos0=%d s0_ok=%d s0_bytes=%zu method=seq_get_data(full)",
           round_0 + 1, req_id, seq, pos0_val, r.s0.ok, r.s0.buf.size());
    auto * rc = ha_recr(ctx);
    if (rc) {
        int32_t ci = ha_find_cell(rc, seq);
        if (ci >= 0) {
            uint32_t msz = rc->size;
            uint32_t n_planes = 1 + rc->n_rs_seq;
            for (uint32_t slot = 0; slot < n_planes; ++slot) {
                for (uint32_t il = 0; il < rc->r_l.size(); ++il) {
                    auto * t = rc->r_l[il];
                    if (!t) continue;
                    size_t ri = static_cast<size_t>(slot) * msz + ci;
                    if (ri >= static_cast<size_t>(t->ne[1])) continue;
                    HaDig d = ha_digest(ha_row(t, slot, ci, msz), t->nb[1]);
                    r.pre_digs.push_back({ il, 'R', slot, d.fnv });
                }
                for (uint32_t il = 0; il < rc->s_l.size(); ++il) {
                    auto * t = rc->s_l[il];
                    if (!t) continue;
                    size_t ri = static_cast<size_t>(slot) * msz + ci;
                    if (ri >= static_cast<size_t>(t->ne[1])) continue;
                    HaDig d = ha_digest(ha_row(t, slot, ci, msz), t->nb[1]);
                    r.pre_digs.push_back({ il, 'S', slot, d.fnv });
                }
            }
            ha_out("HA-PRE-ROUND round=%d pre_digests=%zu planes=%u",
                   round_0 + 1, r.pre_digs.size(), n_planes);
        }
    }
}

// ---- step 2: capture draft tokens (call after step_combined) --------------

static inline void ha_capture_draft(HaRound & r, const std::vector<int> & draft) {
    if (!r.armed) return;
    r.draft = draft;
    ha_out("HA-DRAFT round=%d n_draft=%zu", r.round + 1, draft.size());
}

// ---- step 3: dump all snapshot planes (call after verify decode, before trim)

static inline void ha_dump_snapshots(HaRound & r, llama_context * ctx) {
    if (!r.armed) return;
    auto * rc = ha_recr(ctx);
    if (!rc) { ha_out("HA-ERR no recurrent memory"); return; }
    int32_t ci = ha_find_cell(rc, r.seq);
    if (ci < 0) { ha_out("HA-ERR no cell for seq %d", r.seq); return; }

    int K = static_cast<int>(r.draft.size());
    int n_tok = K + 1;
    uint32_t n_planes = 1 + rc->n_rs_seq;
    int n_slots = (n_tok <= static_cast<int>(n_planes)) ? n_tok : static_cast<int>(n_planes);

    ha_out("HA-SNAP-BEGIN round=%d req=%d seq=%d K=%d n_slots=%d cell=%d cell_pos=%lld",
           r.round + 1, r.req, r.seq, K, n_slots, ci, (long long)rc->cells[ci].pos);

    uint32_t msz = rc->size;
    for (int slot = 0; slot < n_slots; ++slot) {
        int tok = n_tok - 1 - slot;
        int lpos = r.pos0 + tok;
        const char * path_name = (slot == 0) ? "final" : "snap";

        for (uint32_t il = 0; il < rc->r_l.size(); ++il) {
            auto * t = rc->r_l[il];
            if (!t) continue;
            size_t ri = static_cast<size_t>(slot) * msz + ci;
            if (ri >= static_cast<size_t>(t->ne[1])) continue;
            HaDig d = ha_digest(ha_row(t, slot, ci, msz), t->nb[1]);
            ha_out("HA-TRACE ev=%s round=%d req=%d seq=%d layer=%u kind=R pos=%d slot=%d tok=%d "
                   "fnv=%016llx l2=%.8e maxabs=%.8e path=%s",
                   path_name, r.round + 1, r.req, r.seq, il, lpos, slot, tok,
                   (unsigned long long)d.fnv, d.l2, d.maxabs, "pre-trim");
        }
        for (uint32_t il = 0; il < rc->s_l.size(); ++il) {
            auto * t = rc->s_l[il];
            if (!t) continue;
            size_t ri = static_cast<size_t>(slot) * msz + ci;
            if (ri >= static_cast<size_t>(t->ne[1])) continue;
            HaDig d = ha_digest(ha_row(t, slot, ci, msz), t->nb[1]);
            ha_out("HA-TRACE ev=%s round=%d req=%d seq=%d layer=%u kind=S pos=%d slot=%d tok=%d "
                   "fnv=%016llx l2=%.8e maxabs=%.8e path=%s",
                   path_name, r.round + 1, r.req, r.seq, il, lpos, slot, tok,
                   (unsigned long long)d.fnv, d.l2, d.maxabs, "pre-trim");
        }
    }
    ha_out("HA-SNAP-END round=%d req=%d seq=%d", r.round + 1, r.req, r.seq);
}

// ---- step 4: post-trim check and iso-width replay -------------------------
//
// Called after accept + seq_rm. The rollback set rs_idx to K - accepted.
// Slot K-accepted = state after accepted+1 tokens (the keeper).
//
// 1. Dump the current state (at rs_idx) → "post-trim"
// 2. Save rb (serialized)
// 3. Restore S0
// 4. Decode the same K+1 tokens at width K+1
// 5. Rollback to accepted (same seq_rm)
// 6. Compare per-tensor data with rb's slot
// 7. Restore rb
// 8. Report classification

static inline void ha_post_trim_and_replay(
        HaRound & r, llama_context * ctx) {
    if (!r.armed) return;
    auto * rc = ha_recr(ctx);
    if (!rc) return;
    int32_t ci = ha_find_cell(rc, r.seq);
    if (ci < 0) return;

    int K = static_cast<int>(r.draft.size());
    int accepted = -1;

    // read the current rs_idx to infer accepted count
    uint32_t rs = (r.seq < static_cast<int>(rc->rs_idx.size())) ? rc->rs_idx[r.seq] : 0;
    int expected_accepted = K - static_cast<int>(rs);
    accepted = expected_accepted;

    int log_pos = r.pos0 + accepted;
    uint32_t msz = rc->size;

    ha_out("HA-POSTTRIM round=%d req=%d seq=%d K=%d rs_idx=%u inferred_accepted=%d "
           "log_pos=%d cell_pos=%lld",
           r.round + 1, r.req, r.seq, K, rs, accepted, log_pos,
           (long long)rc->cells[ci].pos);

    // dump current state at rs_idx (post-trim)
    for (uint32_t il = 0; il < rc->r_l.size(); ++il) {
        auto * t = rc->r_l[il];
        if (!t) continue;
        HaDig d = ha_digest(ha_row(t, rs, ci, msz), t->nb[1]);
        ha_out("HA-TRACE ev=current round=%d req=%d seq=%d layer=%u kind=R pos=%d slot=%u "
               "fnv=%016llx l2=%.8e maxabs=%.8e path=post-trim",
               r.round + 1, r.req, r.seq, il, log_pos, rs,
               (unsigned long long)d.fnv, d.l2, d.maxabs);
    }
    for (uint32_t il = 0; il < rc->s_l.size(); ++il) {
        auto * t = rc->s_l[il];
        if (!t) continue;
        size_t ri = static_cast<size_t>(rs) * msz + ci;
        if (ri >= static_cast<size_t>(t->ne[1])) continue;
        HaDig d = ha_digest(ha_row(t, rs, ci, msz), t->nb[1]);
        ha_out("HA-TRACE ev=current round=%d req=%d seq=%d layer=%u kind=S pos=%d slot=%u "
               "fnv=%016llx l2=%.8e maxabs=%.8e path=post-trim",
               r.round + 1, r.req, r.seq, il, log_pos, rs,
               (unsigned long long)d.fnv, d.l2, d.maxabs);
    }

    // ---- check 2: R/S planes untouched by the round are still intact ----
    // The round writes snapshot planes 0..K (K drafted tokens). Planes with
    // slot > K hold history from before the round and must not change.
    // KV attention cells at pos < pos0 are a separate check (needs KV cache
    // API; not yet implemented — aw ignores this row for KV until then).
    int pre_ok = 0, pre_bad = 0, pre_skip = 0;
    {
        for (const auto & pd : r.pre_digs) {
            if (static_cast<int>(pd.slot) <= K) { ++pre_skip; continue; }
            const ggml_tensor * t = (pd.kind == 'R')
                ? rc->r_l[pd.il] : rc->s_l[pd.il];
            if (!t) continue;
            size_t ri = static_cast<size_t>(pd.slot) * msz + ci;
            if (ri >= static_cast<size_t>(t->ne[1])) continue;
            HaDig d = ha_digest(ha_row(t, pd.slot, ci, msz), t->nb[1]);
            bool match = (d.fnv == pd.fnv);
            if (match) ++pre_ok; else ++pre_bad;
            if (!match)
                ha_out("HA-PRE-CMP round=%d layer=%u kind=%c slot=%u "
                       "pre_fnv=%016llx post_fnv=%016llx MISMATCH",
                       r.round + 1, pd.il, pd.kind, pd.slot,
                       (unsigned long long)pd.fnv, (unsigned long long)d.fnv);
        }
        ha_out("HA-PRE-CHECK round=%d K=%d checked=%d skip_written=%d match=%d mismatch=%d class=%s",
               r.round + 1, K, pre_ok + pre_bad, pre_skip, pre_ok, pre_bad,
               ha_pre_class(pre_ok, pre_bad));
    }

    // ---- iso-width replay (check 3) ----
    if (!r.s0.ok) {
        ha_out("HA-REPLAY-SKIP round=%d s0 not saved", r.round + 1);
        r.armed = false;
        return;
    }

    // 2. save rb
    HaSnap rb = ha_save(ctx, r.seq);
    if (!rb.ok) {
        ha_out("HA-REPLAY-ERR round=%d cannot save rb", r.round + 1);
        r.armed = false;
        return;
    }

    // save rb per-tensor digests for comparison
    struct LayerDig { uint32_t il; char kind; uint64_t fnv; size_t row_bytes; };
    std::vector<LayerDig> rb_digs;
    for (uint32_t il = 0; il < rc->r_l.size(); ++il) {
        auto * t = rc->r_l[il];
        if (!t) continue;
        HaDig d = ha_digest(ha_row(t, rs, ci, msz), t->nb[1]);
        rb_digs.push_back({ il, 'R', d.fnv, t->nb[1] });
    }
    for (uint32_t il = 0; il < rc->s_l.size(); ++il) {
        auto * t = rc->s_l[il];
        if (!t) continue;
        size_t ri = static_cast<size_t>(rs) * msz + ci;
        if (ri >= static_cast<size_t>(t->ne[1])) continue;
        HaDig d = ha_digest(ha_row(t, rs, ci, msz), t->nb[1]);
        rb_digs.push_back({ il, 'S', d.fnv, t->nb[1] });
    }

    // 3. restore S0
    ha_out("HA-REPLAY-BEGIN round=%d restoring S0", r.round + 1);
    if (!ha_restore(ctx, r.seq, r.s0)) {
        ha_out("HA-REPLAY-ERR round=%d cannot restore S0", r.round + 1);
        ha_restore(ctx, r.seq, rb);
        r.armed = false;
        return;
    }

    // 4. decode the same K+1 tokens
    int n_tok = K + 1;
    std::vector<llama_token> toks(n_tok);
    toks[0] = r.id_last;
    for (int i = 0; i < K; ++i) toks[i + 1] = r.draft[i];

    ha_out("HA-REPLAY-DECODE round=%d n_tokens=%d pos0=%d", r.round + 1, n_tok, r.pos0);

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    bool batch_ok = true;
    for (int i = 0; i < n_tok; ++i) {
        int32_t idx = llama_batch_ext_add_token(b, r.seq, toks[i]);
        if (idx < 0) { batch_ok = false; break; }
        llama_pos p = static_cast<llama_pos>(r.pos0 + i);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    int dec_rc = -1;
    if (batch_ok) {
        dec_rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    }
    llama_batch_ext_free(b);

    if (dec_rc != 0) {
        ha_out("HA-REPLAY-ERR round=%d decode failed rc=%d", r.round + 1, dec_rc);
        ha_restore(ctx, r.seq, rb);
        r.armed = false;
        return;
    }

    // 5. rollback to accepted (same seq_rm as the original)
    llama_pos from = static_cast<llama_pos>(r.pos0 + accepted + 1);
    bool rm_ok = llama_memory_seq_rm(llama_get_memory(ctx), r.seq, from, -1);
    ha_out("HA-REPLAY-RM round=%d from=%d rm_ok=%d", r.round + 1, (int)from, rm_ok);

    // 6. compare per-tensor data
    // After the replay decode of K+1 tokens and rollback K-accepted:
    // the replay's rs_idx should also be K-accepted.
    // Re-read recurrent memory (the pointer doesn't change, but cell state does)
    uint32_t rp_rs = (r.seq < static_cast<int>(rc->rs_idx.size())) ? rc->rs_idx[r.seq] : 0;
    ha_out("HA-REPLAY-RS round=%d replay_rs_idx=%u expected=%u match=%s",
           r.round + 1, rp_rs, rs, rp_rs == rs ? "YES" : "NO");

    int32_t rp_ci = ha_find_cell(rc, r.seq);
    bool all_match = true;
    int mismatches = 0;
    size_t compared = 0;   // rows the replay comparison actually read

    if (rp_ci >= 0) {
        size_t dig_i = 0;
        for (uint32_t il = 0; il < rc->r_l.size(); ++il) {
            auto * t = rc->r_l[il];
            if (!t || dig_i >= rb_digs.size()) continue;
            const uint8_t * rp_data = ha_row(t, rp_rs, rp_ci, msz);
            HaDig d_rp = ha_digest(rp_data, t->nb[1]);
            bool match = (d_rp.fnv == rb_digs[dig_i].fnv);
            if (!match) { all_match = false; ++mismatches; }
            ha_out("HA-CMP ev=replay round=%d req=%d seq=%d layer=%u kind=R pos=%d "
                   "rb_fnv=%016llx replay_fnv=%016llx match=%s path=iso-replay",
                   r.round + 1, r.req, r.seq, il, log_pos,
                   (unsigned long long)rb_digs[dig_i].fnv,
                   (unsigned long long)d_rp.fnv,
                   match ? "YES" : "NO");
            ++dig_i; ++compared;
        }
        for (uint32_t il = 0; il < rc->s_l.size(); ++il) {
            auto * t = rc->s_l[il];
            if (!t || dig_i >= rb_digs.size()) continue;
            size_t ri = static_cast<size_t>(rp_rs) * msz + rp_ci;
            if (ri >= static_cast<size_t>(t->ne[1])) { ++dig_i; continue; }
            const uint8_t * rp_data = ha_row(t, rp_rs, rp_ci, msz);
            HaDig d_rp = ha_digest(rp_data, t->nb[1]);
            bool match = (d_rp.fnv == rb_digs[dig_i].fnv);
            if (!match) { all_match = false; ++mismatches; }
            ha_out("HA-CMP ev=replay round=%d req=%d seq=%d layer=%u kind=S pos=%d "
                   "rb_fnv=%016llx replay_fnv=%016llx match=%s path=iso-replay",
                   r.round + 1, r.req, r.seq, il, log_pos,
                   (unsigned long long)rb_digs[dig_i].fnv,
                   (unsigned long long)d_rp.fnv,
                   match ? "YES" : "NO");
            ++dig_i; ++compared;
        }
    }

    // 7. restore rb to continue the main loop
    ha_out("HA-REPLAY-RESTORE round=%d restoring rb", r.round + 1);
    if (!ha_restore(ctx, r.seq, rb)) {
        ha_out("HA-REPLAY-CRIT round=%d cannot restore rb — the main loop state is corrupt", r.round + 1);
    }

    // 8. classification, from the two checks that compare something:
    //    check2 = the R/S planes the round did not write (slot > K) still hold
    //             their pre-round digests (computed above), and
    //    check3 = the iso-width replay reproduces the post-trim rows.
    //    There is no check1: the pre-round snapshot and the post-trim dump read
    //    the same physical rows of the same cell, so a comparison of the two is
    //    an identity, not evidence; the field is left out rather than printed
    //    as a pass. The classification follows check3 alone, check2 is reported
    //    for the record. Neither check is reported as a pass when it compared
    //    nothing (no plane past K, or no replay cell), so a green word here
    //    always means rows were read and matched. Provisional: KV attention
    //    cells at pos < pos0 are not checked yet.
    const char * c2 = ha_pre_class(pre_ok, pre_bad);
    const char * c3 = (compared == 0) ? "no-rows-compared" : (all_match ? "PASS" : "FAIL");
    const char * classification = (compared == 0) ? "no-verdict(no rows compared)"
                                 : (all_match ? "H-B-only(provisional)" : "H-A");
    ha_out("HA-RESULT round=%d req=%d seq=%d K=%d accepted=%d "
           "check2=%s check3=%s classification=%s compared=%zu mismatches=%d pre_mismatch=%d",
           r.round + 1, r.req, r.seq, K, accepted, c2, c3, classification,
           compared, mismatches, pre_bad);

    r.armed = false;
}
