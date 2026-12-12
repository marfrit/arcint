#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace lgc {

// The spill guard: a start whose device-resident demand plus the growth a request adds beyond
// the full prediction does not fit the card is refused. Pure, so the rule and its message are
// unit-tested with no device; the backend supplies libllama's accounting and the driver's card
// figure.
//
// THE RULE, from the card's calibration points (`measured-here`, B60, xe's region total
// 24,480 MiB, not OpenCL's 23,256). The full prediction is the target context's breakdown by
// kind plus the draft context's own breakdown (the in-model MTP context at the agent's
// 262,144: KV 416 + reserve/compute 316 + head rows 172 = 904 MiB), the expert cache's own
// on-card bytes, this process's fdinfo bytes above that demand, and the other clients' share.
// The growth beyond it at measured peaks: agent 24,196 - (22,998 + 904) = 294 MiB; Inkling
// with --llama-swa-window 22,031 - 21,800 = 231; Flash-Next after its first request 26,306 -
// 26,122 = 184 and 26,294 - 26,122 = 172 (two measured legs); Inkling 65,536 full SWA
// 23,686 - 23,460 = 226. The worst is 294; the headroom
// is 128 MiB, because a 512 MiB headroom would refuse the agent, a config measured to run.
// Constant, not environment: a start rule's number is not a knob.
inline constexpr size_t kSpillGrowthHeadroomBytes = 128ull << 20;
inline constexpr size_t kSpillGrowthMarginBytes = 422ull << 20;   // 294 worst + 128 headroom


// The flag unit is MiB; the cache projection takes bytes. This is the one conversion, so a
// caller cannot shift twice.
inline constexpr size_t cache_flag_bytes(size_t flag_mib) { return flag_mib << 20; }

// --llama-allow-spill's unit is GiB; the rule takes bytes. One conversion, as above.
inline constexpr size_t spill_budget_bytes(size_t gib) { return gib << 30; }

// The host floor a spill must leave free. A spill goes into xe system-memory BOs, whose
// pages are shmem taken from the host's system memory: they are invisible to this process's
// RSS and are not charged to its cgroup, so no figure arcint reads for itself or its cgroup
// bounds them. While a full-budget spill runs, the host still needs room for its kernel, the
// page cache, and every other session on it (the OOM of 2026-12-06 was the card job's shmem
// beside the serving sessions on the same host). 2 GiB is that room: below it the host's reclaim
// cannot keep the servicing process alive under a spill. Constant, not an environment knob:
// a start rule's number is not a knob.
inline constexpr size_t kSpillHostFloorBytes = 2ull << 30;

// The budget bounds the overshoot before the host question is asked: a start whose
// `accounted - card_total` is above the budget is refused whatever MemAvailable says, since
// the flag is the largest spill the operator accepts. The host question is then asked about
// the whole budget, the worst case a spill of this start can reach.
//
// Whether a spill of `budget_bytes` leaves the host's `floor_bytes` free:
// host_available - budget >= floor. `host_available_bytes` is 0 when the figure is unknown
// (an unreadable /proc/meminfo), and unknown never allows a spill: a blind allow is the
// defect this rule exists to remove.
bool spill_host_allows(size_t budget_bytes, size_t host_available_bytes, size_t floor_bytes);

// /proc/meminfo's MemAvailable in bytes; 0 when the file, the field or its number cannot be
// read (the guard treats 0 as unknown and refuses). The path is a parameter so a cell feeds
// a fixture file; production passes "/proc/meminfo". xe's BO backups are shmem allocated
// from host system memory and outside this process's RSS and its cgroup, which is why the
// host figure, not a cgroup figure, is the right bound for what a spill may take.
size_t host_mem_available_bytes(const char* meminfo_path);

// Device-resident demand by kind: libllama's memory breakdown for the target (device buffer
// types only), the expert cache's own on-card figure (its slots, Q8_0 banks, gather mirror and
// loan tail are allocated outside the breakdown), the draft model/context/head, deliberate
// host-resident bytes (never a refusal reason: Flash-Next's 40.94 GiB pinned expert bank is
// by design), the card's total, and what other clients and the kernel hold. `other_clients` is
// the probe's used - fdinfo_vram0 when both are figures. `process_vram0` is this process's
// residency; bytes it holds above the known demand (a projector, lazily grown scratch, the KV
// stream, anything the grep list misses) are the `unlisted` term, so they count too.
struct SpillFacts {
    size_t weights       = 0;   // device weights
    size_t context       = 0;   // device KV and recurrent context
    size_t compute       = 0;   // device compute buffers
    size_t cache_device  = 0;   // the expert cache's on-card bytes (slots, Q8_0 banks, gather mirror, loan tail)
    size_t cache_flag_mib = 0;  // the --llama-expert-cache value that produced cache_device (0: no cache)
    // the cache's real accounting: flag MiB -> on-card bytes, no allocation (the llama
    // projection). The argument is the flag's MiB, not bytes; the backend shifts once.
    std::function<size_t(size_t)> cache_project;
    size_t draft_device  = 0;   // the MTP/DFlash draft model, its context and the draft head rows
    size_t host_by_design = 0;  // host buffers + pinned expert banks; logged, not summed
    size_t card_total     = 0;
    bool   card_from_driver = false;   // xe's region total (true) or OpenCL's global size
    size_t process_vram0  = 0;   // this process's fdinfo residency on the card; 0 when not known
    size_t other_clients  = 0;   // used - process vram0; 0 when not known
    size_t margin         = kSpillGrowthMarginBytes;
    int    n_ctx          = 0;   // the context being started
    size_t spill_budget   = 0;   // --llama-allow-spill <GiB> in bytes; 0 = off (refuse as without it); the ceiling for `overshoot`
    size_t host_available = 0;   // the host's MemAvailable in bytes; 0 = unknown (never allows)
};

struct SpillDecision {
    bool        fits   = true;   // accounted <= card_total
    bool        refuse = false;  // !fits and no spill budget the host can cover
    size_t      accounted = 0;    // weights + context + compute + cache + draft + unlisted + other + margin
    int         fit_n_ctx = 0;    // an --n-ctx whose context share fits the headroom, 0 if none
    size_t      fit_cache = 0;    // the free on-card bytes the cache could take, 0 if none
    size_t      fit_cache_flag_mib = 0;  // the --llama-expert-cache flag value whose projection fits
    size_t      unlisted  = 0;    // process device bytes fdinfo holds above the known demand
    size_t      overshoot = 0;    // accounted - card_total: the spill this start needs; 0 when it fits
    bool        spill_allowed = false;  // !fits, the overshoot inside the budget, and the host can cover it
    std::string text;             // the start line or the refusal, naming every part
};

// The decision and its one message. No device; ARCINT_GUARD_TRACE=1 logs the cache search's probes.
SpillDecision spill_guard(const SpillFacts& facts);

}  // namespace lgc
