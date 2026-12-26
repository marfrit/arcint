// Lossless CPU N-gram copy-lookup drafter (zero VRAM, sub-5 us at 256k context).
//
// Searches a lane's exact token history for the most recent occurrence of the
// trailing N-gram ending at `id_last`, and proposes up to `n_max` verbatim
// following tokens for target verification. Inspired by B-Line's `--copy-lookup`
// (nanowire.sh, 2026-12-25): during file edits / refactors, verbatim spans are
// verified in one target pass with bit-exact lossless output.
//
// Pure C++ (no llama.cpp dependency): testable on any host without a GPU.
#pragma once

#include "exec/bytes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lgc {

class CopyLookupLane {
public:
    static constexpr uint32_t kEmpty    = 0xffffffffu;
    static constexpr size_t   kBuckets  = 1u << 17;   // 131,072 buckets (512 KiB per lane)
    static constexpr size_t   kMask     = kBuckets - 1;
    static constexpr int      kMaxProbe = 16;

    explicit CopyLookupLane(int ngram = 4)
        : ngram_(std::max(2, ngram)), head_(kBuckets, kEmpty) {}

    int    ngram() const { return ngram_; }
    size_t size() const { return tokens_.size(); }
    const std::vector<int>& tokens() const { return tokens_; }

    void clear() {
        // Fast clear: only touch buckets we populated when small, else full fill.
        if (tokens_.size() < kBuckets / 4) {
            for (size_t i = 0; i < prev_.size(); ++i) {
                if (i + static_cast<size_t>(ngram_) <= tokens_.size()) {
                    head_[hash_at(i)] = kEmpty;
                }
            }
        } else {
            std::fill(head_.begin(), head_.end(), kEmpty);
        }
        tokens_.clear();
        prev_.clear();
    }

    // Drop tokens at positions >= from, restoring exact earlier hash chains.
    void truncate(size_t from) {
        if (from >= tokens_.size()) return;
        const size_t n_old = tokens_.size();
        // Every indexed n-gram starting at `s` covers [s, s + ngram_).
        // Remove in exact reverse insertion order so head_[b] pops cleanly.
        const size_t first_invalid = (from >= static_cast<size_t>(ngram_))
                                         ? (from - static_cast<size_t>(ngram_) + 1)
                                         : 0;
        if (n_old >= static_cast<size_t>(ngram_)) {
            const size_t last_start = n_old - static_cast<size_t>(ngram_);
            for (size_t s = last_start + 1; s-- > first_invalid;) {
                const size_t b = hash_at(s);
                head_[b]       = prev_[s];
                prev_[s]       = kEmpty;
            }
        }
        tokens_.resize(from);
        prev_.resize(from);
    }

    // Record decoded tokens [pos, pos + n). If pos < tokens_.size(), truncates
    // to pos first; if pos > tokens_.size() (e.g. after a gap), clears so the
    // history never holds uninitialized holes.
    void feed(const int* toks, size_t n, size_t pos) {
        if (n == 0) return;
        if (pos < tokens_.size()) {
            truncate(pos);
        } else if (pos > tokens_.size()) {
            // Cannot index across an unknown gap; keep positions honest.
            clear();
            return;
        }
        const size_t old_n = tokens_.size();
        tokens_.insert(tokens_.end(), toks, toks + n);
        prev_.resize(tokens_.size(), kEmpty);

        // Insert every newly completed n-gram ending at index e in [old_n, tokens_.size()).
        const size_t start_begin = (old_n >= static_cast<size_t>(ngram_) - 1)
                                       ? (old_n - (static_cast<size_t>(ngram_) - 1))
                                       : 0;
        if (tokens_.size() >= static_cast<size_t>(ngram_)) {
            const size_t start_end = tokens_.size() - static_cast<size_t>(ngram_);
            for (size_t s = start_begin; s <= start_end; ++s) {
                const size_t b = hash_at(s);
                prev_[s]       = head_[b];
                head_[b]       = static_cast<uint32_t>(s);
            }
        }
    }

    // Propose up to `n_max` tokens following `id_last` at `pos0` (where `tokens_`
    // holds [0, pos0) and `id_last` is the uncommitted token at position `pos0`).
    // Returns number of drafted tokens appended to `out` (clears `out` first).
    size_t draft(int id_last, size_t pos0, int n_max, std::vector<int>& out) const {
        out.clear();
        if (n_max <= 0) return 0;
        const size_t ng = static_cast<size_t>(ngram_);
        if (pos0 < ng - 1 || pos0 > tokens_.size()) return 0;

        // Build query hash of [tokens_[pos0 - (ng - 1) .. pos0 - 1], id_last].
        const size_t q_base = pos0 - (ng - 1);
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (size_t j = 0; j + 1 < ng; ++j) h = mix(h, static_cast<uint32_t>(tokens_[q_base + j]));
        h = mix(h, static_cast<uint32_t>(id_last));
        const size_t b = static_cast<size_t>(h & kMask);

        uint32_t p = head_[b];
        for (int probe = 0; p != kEmpty && probe < kMaxProbe; ++probe, p = prev_[p]) {
            const size_t match_end = static_cast<size_t>(p) + ng;
            // Must lie strictly before pos0 so at least one following token exists.
            if (match_end >= pos0) continue;
            // Exact N-gram verification (no hash-collision false positives).
            bool eq = (tokens_[p + ng - 1] == id_last);
            for (size_t j = 0; eq && j + 1 < ng; ++j) {
                if (tokens_[p + j] != tokens_[q_base + j]) eq = false;
            }
            if (!eq) continue;

            // Found most-recent exact match: copy up to n_max following tokens
            // strictly within [match_end, pos0).
            const size_t avail = pos0 - match_end;
            const size_t take  = std::min(avail, static_cast<size_t>(n_max));
            out.assign(tokens_.begin() + static_cast<std::ptrdiff_t>(match_end),
                       tokens_.begin() + static_cast<std::ptrdiff_t>(match_end + take));
            return take;
        }
        return 0;
    }

    // Serialize exact history [0, n) for context checkpoints.
    Bytes save_state(size_t n) const {
        if (n > tokens_.size()) return {};
        Bytes out;
        out.resize(12 + n * sizeof(int32_t));
        std::memcpy(out.data(), "ARCL", 4);
        const uint32_t ver = 1;
        const uint32_t cnt = static_cast<uint32_t>(n);
        std::memcpy(out.data() + 4, &ver, 4);
        std::memcpy(out.data() + 8, &cnt, 4);
        for (size_t i = 0; i < n; ++i) {
            const int32_t v = static_cast<int32_t>(tokens_[i]);
            std::memcpy(out.data() + 12 + i * sizeof(int32_t), &v, sizeof(int32_t));
        }
        return out;
    }

    // Restore serialized history; returns true if valid and matches `n`.
    bool load_state(size_t n, const Bytes& state) {
        clear();
        if (state.size() < 12) return false;
        if (std::memcmp(state.data(), "ARCL", 4) != 0) return false;
        uint32_t ver = 0, cnt = 0;
        std::memcpy(&ver, state.data() + 4, 4);
        std::memcpy(&cnt, state.data() + 8, 4);
        if (ver != 1 || cnt != n || state.size() != 12 + static_cast<size_t>(cnt) * sizeof(int32_t)) return false;
        std::vector<int> buf(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            int32_t v = 0;
            std::memcpy(&v, state.data() + 12 + i * sizeof(int32_t), sizeof(int32_t));
            buf[i] = static_cast<int>(v);
        }
        feed(buf.data(), buf.size(), 0);
        return true;
    }

private:
    static uint64_t mix(uint64_t h, uint32_t x) {
        h ^= static_cast<uint64_t>(x) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
        return h ^ (h >> 31);
    }

    size_t hash_at(size_t start) const {
        uint64_t h = 0x9e3779b97f4a7c15ull;
        const size_t ng = static_cast<size_t>(ngram_);
        for (size_t j = 0; j < ng; ++j) h = mix(h, static_cast<uint32_t>(tokens_[start + j]));
        return static_cast<size_t>(h & kMask);
    }

    int                   ngram_ = 4;
    std::vector<int>      tokens_;
    std::vector<uint32_t> prev_;
    std::vector<uint32_t> head_;
};

// Pack/unpack two opaque Bytes payloads (used by CopyLookupOverlay to carry both
// the inner drafter's carried_state and the copy-lookup token history in one checkpoint).
inline Bytes pack_copy_overlay_state(const Bytes& inner, const Bytes& copy) {
    Bytes out;
    out.resize(12 + inner.size() + copy.size());
    std::memcpy(out.data(), "ARCO", 4);
    const uint32_t n_in = static_cast<uint32_t>(inner.size());
    const uint32_t n_cp = static_cast<uint32_t>(copy.size());
    std::memcpy(out.data() + 4, &n_in, 4);
    std::memcpy(out.data() + 8, &n_cp, 4);
    if (!inner.empty()) std::memcpy(out.data() + 12, inner.data(), inner.size());
    if (!copy.empty()) std::memcpy(out.data() + 12 + inner.size(), copy.data(), copy.size());
    return out;
}

inline bool unpack_copy_overlay_state(const Bytes& blob, Bytes& inner, Bytes& copy) {
    inner.clear();
    copy.clear();
    if (blob.size() < 12 || std::memcmp(blob.data(), "ARCO", 4) != 0) return false;
    uint32_t n_in = 0, n_cp = 0;
    std::memcpy(&n_in, blob.data() + 4, 4);
    std::memcpy(&n_cp, blob.data() + 8, 4);
    if (blob.size() != 12 + static_cast<size_t>(n_in) + static_cast<size_t>(n_cp)) return false;
    inner.assign(blob.begin() + 12, blob.begin() + 12 + static_cast<std::ptrdiff_t>(n_in));
    copy.assign(blob.begin() + 12 + static_cast<std::ptrdiff_t>(n_in), blob.end());
    return true;
}

}  // namespace lgc
