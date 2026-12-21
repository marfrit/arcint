// Debug tracing of speculative-decode bookkeeping: seq_rm, checkpoint
// save/restore, inject, verify — behind ARCINT_STATE_TRACE=1 (default off,
// no cost when off, no graph or arithmetic change when on).
// Coordinated format with the MTP lane's instrumentation.
#pragma once

#ifdef ARCINT_LLAMA

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "util/log.h"

namespace lgc {

inline bool state_trace_on() {
    const char* v = std::getenv("ARCINT_STATE_TRACE");
    return v != nullptr && v[0] == '1';
}

inline uint64_t state_trace_sum(const void* data, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline void st_seq_rm(unsigned long long rid, int seq, const char* who,
                       long long p0, long long p1, bool ret, const char* why) {
    log::warn("st", "STATE-TRACE ev=seq_rm rid=%llu slot=%d seq=%d who=%s p0=%lld p1=%lld ret=%d why=%s",
              rid, seq, seq, who, p0, p1, ret ? 1 : 0, why);
}

inline void st_ckpt(unsigned long long rid, int seq, const char* op,
                     size_t pos, int idx, uint64_t sum, const char* fallback) {
    log::warn("st", "STATE-TRACE ev=ckpt rid=%llu slot=%d seq=%d op=%s pos=%zu idx=%d sum=%016llx fallback=%s",
              rid, seq, seq, op, pos, idx, static_cast<unsigned long long>(sum), fallback);
}

inline void st_inject(unsigned long long rid, int seq,
                       long long p0, long long p1, long long dft_pos_max) {
    log::warn("st", "STATE-TRACE ev=inject rid=%llu slot=%d seq=%d p0=%lld p1=%lld dft_pos_max=%lld",
              rid, seq, seq, p0, p1, dft_pos_max);
}

inline void st_verify(unsigned long long rid, int seq, int round,
                       int proposed, int accepted, long long tgt_npast_before,
                       long long tgt_npast_after, long long dft_npast, size_t tap_pos) {
    log::warn("st", "STATE-TRACE ev=verify rid=%llu slot=%d seq=%d round=%d proposed=%d accepted=%d "
              "tgt_npast_before=%lld tgt_npast_after=%lld dft_npast=%lld tap_pos=%zu",
              rid, seq, seq, round, proposed, accepted,
              tgt_npast_before, tgt_npast_after, dft_npast, tap_pos);
}

inline void st_swa_trim(unsigned long long rid, int seq, bool ok,
                          long long want, long long got) {
    log::warn("st", "STATE-TRACE ev=swa_trim rid=%llu slot=%d seq=%d ok=%d want=%lld got=%lld",
              rid, seq, seq, ok ? 1 : 0, want, got);
}

inline void st_mismatch(unsigned long long rid, int seq, const char* what,
                          long long tgt, long long dft) {
    log::warn("st", "STATE-TRACE ev=mismatch rid=%llu slot=%d seq=%d what=%s tgt=%lld dft=%lld",
              rid, seq, seq, what, tgt, dft);
}

inline void st_rec_state(unsigned long long rid, int seq, const char* op,
                           size_t pos, uint64_t sum) {
    log::warn("st", "STATE-TRACE ev=rec_state rid=%llu slot=%d seq=%d op=%s pos=%zu sum=%016llx",
              rid, seq, seq, op, pos, static_cast<unsigned long long>(sum));
}

inline void st_rec_state_cmp(unsigned long long rid, int seq, const char* op,
                              size_t pos, const uint8_t* data, size_t n) {
    uint64_t sum = state_trace_sum(data, n);
    log::warn("st", "STATE-TRACE ev=rec_state rid=%llu slot=%d seq=%d op=%s pos=%zu bytes=%zu sum=%016llx",
              rid, seq, seq, op, pos, n, static_cast<unsigned long long>(sum));

    // Dump exactly the first rollback blob and its matching clean blob.
    // Set ARCINT_STATE_TRACE_DIR to a directory; set ARCINT_STATE_TRACE_POS
    // to a position to dump (0 = first rollback position).
    const char* dir = std::getenv("ARCINT_STATE_TRACE_DIR");
    if (dir == nullptr || dir[0] == 0) return;

    static thread_local bool dumped_rb = false;
    static thread_local bool dumped_cl = false;
    const char* tgt_s = std::getenv("ARCINT_STATE_TRACE_POS");
    size_t tgt_pos = (tgt_s && tgt_s[0]) ? static_cast<size_t>(std::atol(tgt_s)) : 0;

    if (std::strcmp(op, "rollback") == 0 && !dumped_rb) {
        size_t dump_pos = (tgt_pos == 0) ? pos : tgt_pos;
        if (pos == dump_pos) {
            char path[512];
            snprintf(path, sizeof(path), "%s/rollback_pos%zu.bin", dir, pos);
            FILE* f = fopen(path, "wb");
            if (f) { fwrite(data, 1, n, f); fclose(f); }
            log::warn("st", "STATE-TRACE ev=dump_rb pos=%zu bytes=%zu", pos, n);
            dumped_rb = true;
        }
    } else if (std::strcmp(op, "clean") == 0 && !dumped_cl) {
        size_t dump_pos = (tgt_pos == 0) ? pos : tgt_pos;
        if (pos == dump_pos) {
            char path[512];
            snprintf(path, sizeof(path), "%s/clean_pos%zu.bin", dir, pos);
            FILE* f = fopen(path, "wb");
            if (f) { fwrite(data, 1, n, f); fclose(f); }
            log::warn("st", "STATE-TRACE ev=dump_cl pos=%zu bytes=%zu", pos, n);
            dumped_cl = true;
        }
    }
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
