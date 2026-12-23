#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "api/handlers.h"
#include "api/responses.h"

// The in-memory response store (docs/campaigns/feyntalk.md "State (point 4)",
// W3). One per process, owned by Context; no disk, no restart survival.
namespace lgc::api {

struct StoredResponse {
    std::string id;
    int64_t     created_at   = 0;
    int64_t     completed_at = 0;
    std::string status;                       // completed / incomplete / failed
    int         lane = -1;                    // affinity: the lane that served it
    int         slot = -1;                    // the lease index (named lane: its seq)
    std::string previous_response_id;         // its own chain, "" for a first turn
    std::string session;                      // arcint.session (optional)
    bool        background   = false;         // arcint.priority == "background"
    ChatRequest chat;                         // the input half (mapping, no assistant turn)
    nlohmann::json output_items = nlohmann::json::array();  // the output half
    int            prompt_tokens = 0;
    std::vector<int> prompt_ids;              // the ids of the prompt it served (both modes)
    std::vector<int> output_ids;              // the ids it emitted, in order (empty unless complete)
    std::string    output_text;               // those segments' text (empty unless complete)
    bool           output_ids_complete = false;  // every segment drive handed out had an id
    bool           prompt_truncated    = false;  // its fit pass dropped a reasoning block
    std::string    prompt;                    // the rendered prompt, for the hash check
    std::string    prefix_hash;              // sha256 of `prompt` (text mode)
    std::string    renderer_hash;            // W6
    nlohmann::json usage               = nullptr;
    nlohmann::json error               = nullptr;
    nlohmann::json incomplete_details  = nullptr;
    // Held by the in-flight registry too (W4); unused in W3.
    std::shared_ptr<std::atomic<bool>> cancel;
    int64_t  last_used = 0;                  // wall seconds, for the TTL
    uint64_t use_seq   = 0;                  // store-assigned LRU order
    uint64_t bytes     = 0;                  // what this entry retains
    // Explicit agent-driven snapshot state (POST /v1/responses/{id}/snapshot).
    // Pinned entries are exempt from LRU eviction and TTL sweep until dropped.
    bool        pinned      = false;
    std::string snapshot_id;
    int64_t     pinned_at   = 0;
    bool        persisted   = false;
    std::shared_ptr<const std::vector<uint8_t>> kv_state;
    std::vector<int>                            kv_tokens;
};

struct SnapshotInfo {
    std::string id;
    std::string response_id;
    std::string session;
    int         lane          = -1;
    int         slot          = -1;
    int         prompt_tokens = 0;
    int         output_tokens = 0;
    uint64_t    bytes         = 0;
    uint64_t    kv_bytes      = 0;
    bool        kv_captured   = false;
    bool        persisted     = false;
    int64_t     created_at    = 0;
    int64_t     pinned_at     = 0;
};

nlohmann::json snapshot_info_json(const SnapshotInfo& info);

// Per-lane limits, LRU eviction by `last_used`, TTL sweep. Operator flags fill
// Limits; entries == 0 disables retention entirely (review R4).
// A response that is running right now (docs/campaigns/feyntalk.md Cancel, W4):
// the id registered before the first event, its cancel flag and the prepared
// request, so a cancel POST can answer the in-progress snapshot. `store=false`
// is registered too and removed when the request ends.
struct InFlightResponse {
    std::string                       id;
    int                               lane = -1;
    std::shared_ptr<std::atomic<bool>> cancel;
    std::shared_ptr<PreparedResponse> prep;   // alive for the snapshot, not copied
};

class ResponseStore {
public:
    struct Limits {
        int      entries = 32;
        uint64_t bytes   = 16ull * 1024 * 1024;
        int64_t  ttl_s   = 24 * 60 * 60;
    };

    explicit ResponseStore(Limits limits);

    // Stores (and evicts) unless entries is 0. Computes `bytes`.
    void put(std::shared_ptr<StoredResponse> entry);
    // Lane-scoped: a different lane is not found. Sweeps expired entries and
    // touches `last_used`.
    std::shared_ptr<StoredResponse> get(const std::string& id, int lane);
    void erase(const std::string& id);
    // Any stored entry, regardless of lane: the cancel POST has no lane.
    std::shared_ptr<StoredResponse> find_stored_any(const std::string& id);

    // The in-flight registry (W4): begin before the first event, end on every
    // exit. A cancel POST finds it here first, then a terminal stored entry.
    void begin_in_flight(std::shared_ptr<InFlightResponse> entry);
    std::shared_ptr<InFlightResponse> find_in_flight(const std::string& id);
    void end_in_flight(const std::string& id);
    // The TTL sweep, driven by `now`; put/get call it with the wall clock.
    void sweep(int64_t now);

    // Explicit snapshots: pin a stored response against LRU/TTL eviction
    // (optionally with captured KV state and disk persistence under persist_dir_).
    void set_persist_dir(const std::string& dir);
    int  load_persisted_snapshots();
    std::optional<SnapshotInfo> pin_snapshot(
        const std::string& response_id,
        std::shared_ptr<const std::vector<uint8_t>> kv_state = nullptr,
        std::vector<int> kv_tokens = {},
        std::string* error = nullptr);
    std::vector<SnapshotInfo> list_snapshots() const;
    std::optional<SnapshotInfo> drop_snapshot(const std::string& id_or_response_id);

    int      entries() const;
    int      snapshot_count() const;
    uint64_t bytes() const;
    Limits   limits() const;

private:
    void evict_lane_locked(int lane, int64_t now);
    bool persist_snapshot_locked(const StoredResponse& e, std::string* error) const;
    void remove_persisted_files(const std::string& response_id) const;

    mutable std::mutex mutex_;
    Limits             limits_;
    std::string        persist_dir_;
    uint64_t           use_counter_ = 0;
    std::unordered_map<std::string, std::shared_ptr<StoredResponse>> entries_;
    std::unordered_map<std::string, std::shared_ptr<InFlightResponse>> in_flight_;
};

// sha256 of a byte string as lowercase hex: the prefix hash the campaign names.
std::string sha256_hex(std::string_view bytes);

// Whether remember() keeps the turn: store=true, a store, and retention on
// (Limits::entries > 0). arcint.output_ids_stored is this and complete ids.
bool will_remember(const Context& ctx, const PreparedResponse& prep);

// Stores a finished turn when will_remember() holds. The assistant turn is not
// appended to `chat`; the continuation rebuilds it from `output_items` (message
// text and function_call items), and serves `prompt_ids` + `output_ids` when
// its render still starts with `prompt` + `output_text` (prepare_response).
void remember(const Context& ctx, const PreparedResponse& prep,
              const nlohmann::json& resource, int slot, const OutputIds& out);

// A continuation the server treated as broken must not be silently continued
// again: evicts the entry it referenced.
void evict_continuation(const Context& ctx, const std::string& id);

}  // namespace lgc::api
