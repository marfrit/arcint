#include "api/responses_state.h"

#include <algorithm>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_map>

#include "api/generate.h"
#include "util/log.h"
#include "util/sha256.h"

// The response store (docs/campaigns/feyntalk.md "State (point 4)", W3). No
// disk, no restart survival; one store per process, all access under one mutex.
namespace lgc::api {
namespace {

int64_t now_seconds_store() { return static_cast<int64_t>(std::time(nullptr)); }

// What an entry retains: the prompt ids dominate, the rendered prompt and the
// output items follow (the campaign's 16 MiB budget is stated in those terms).
uint64_t entry_bytes(const StoredResponse& e) {
    uint64_t n = 256;
    n += e.prompt.size();
    n += e.prompt_ids.size() * sizeof(int);
#if ARCINT_OUTIDS_RED != 8
    n += e.output_ids.size() * sizeof(int);   // red case 8 (M-h) leaves them out
#endif
    n += e.output_text.size();
    for (const ChatMessage& m : e.chat.messages) {
        n += m.role.size() + m.content.size() + m.name.size() + m.tool_call_id.size();
        for (const ImagePart& img : m.images) n += img.url.size();
        for (const ToolCall& c : m.tool_calls)
            n += c.id.size() + c.name.size() + c.arguments.size();
    }
    for (const ToolSpec& t : e.chat.tools)
        n += t.name.size() + t.description.size() + t.parameters.dump().size();
    n += e.output_items.dump().size();
    n += e.prefix_hash.size() + e.renderer_hash.size() + e.previous_response_id.size() +
         e.session.size();
    return n;
}

bool safe_response_filename(std::string_view id) {
    if (id.empty() || id.size() > 128) return false;
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

SnapshotInfo make_snapshot_info(const StoredResponse& e) {
    SnapshotInfo info;
    info.id            = e.snapshot_id.empty() ? ("snap-" + e.id) : e.snapshot_id;
    info.response_id   = e.id;
    info.session       = e.session;
    info.lane          = e.lane;
    info.slot          = e.slot;
    info.prompt_tokens = e.prompt_tokens;
    info.output_tokens = static_cast<int>(e.output_ids.size());
    info.bytes         = e.bytes;
    info.kv_bytes      = e.kv_state ? static_cast<uint64_t>(e.kv_state->size()) : 0;
    info.kv_captured   = e.kv_state && !e.kv_state->empty();
    info.persisted     = e.persisted;
    info.created_at    = e.created_at;
    info.pinned_at     = e.pinned_at;
    return info;
}

nlohmann::json serialize_chat_request(const ChatRequest& chat) {
    using json = nlohmann::json;
    json msgs = json::array();
    for (const ChatMessage& m : chat.messages) {
        json jm = {{"role", m.role}, {"content", m.content}};
        if (!m.reasoning.empty()) jm["reasoning"] = m.reasoning;
        if (!m.name.empty()) jm["name"] = m.name;
        if (!m.tool_call_id.empty()) jm["tool_call_id"] = m.tool_call_id;
        if (!m.images.empty()) {
            json imgs = json::array();
            for (const ImagePart& img : m.images) imgs.push_back(img.url);
            jm["images"] = std::move(imgs);
        }
        if (!m.tool_calls.empty()) {
            json calls = json::array();
            for (const ToolCall& c : m.tool_calls) {
                calls.push_back({{"id", c.id}, {"name", c.name}, {"arguments", c.arguments}});
            }
            jm["tool_calls"] = std::move(calls);
        }
        msgs.push_back(std::move(jm));
    }
    json tools = json::array();
    for (const ToolSpec& t : chat.tools) {
        tools.push_back({{"name", t.name},
                         {"description", t.description},
                         {"parameters", nlohmann::json::parse(t.parameters.dump(), nullptr, false)}});
    }
    return json{{"model", chat.model},
                {"messages", std::move(msgs)},
                {"tools", std::move(tools)},
                {"tool_choice", chat.tool_choice},
                {"parallel_tool_calls", chat.parallel_tool_calls},
                {"enable_thinking", chat.enable_thinking},
                {"has_enable_thinking", chat.has_enable_thinking},
                {"preserve_thinking", chat.preserve_thinking},
                {"has_preserve_thinking", chat.has_preserve_thinking},
                {"reasoning_effort", chat.reasoning_effort}};
}

bool deserialize_chat_request(const nlohmann::json& j, ChatRequest& chat) {
    if (!j.is_object()) return false;
    chat.model                 = j.value("model", std::string());
    chat.tool_choice           = j.value("tool_choice", std::string("auto"));
    chat.parallel_tool_calls   = j.value("parallel_tool_calls", true);
    chat.enable_thinking       = j.value("enable_thinking", true);
    chat.has_enable_thinking   = j.value("has_enable_thinking", false);
    chat.preserve_thinking     = j.value("preserve_thinking", false);
    chat.has_preserve_thinking = j.value("has_preserve_thinking", false);
    chat.reasoning_effort      = j.value("reasoning_effort", std::string());
    if (j.contains("messages") && j["messages"].is_array()) {
        for (const auto& jm : j["messages"]) {
            if (!jm.is_object()) continue;
            ChatMessage m;
            m.role         = jm.value("role", std::string());
            m.content      = jm.value("content", std::string());
            m.reasoning    = jm.value("reasoning", std::string());
            m.name         = jm.value("name", std::string());
            m.tool_call_id = jm.value("tool_call_id", std::string());
            if (jm.contains("images") && jm["images"].is_array()) {
                for (const auto& url : jm["images"]) {
                    if (url.is_string()) m.images.push_back(ImagePart{url.get<std::string>()});
                }
            }
            if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
                for (const auto& jc : jm["tool_calls"]) {
                    if (!jc.is_object()) continue;
                    ToolCall c;
                    c.id        = jc.value("id", std::string());
                    c.name      = jc.value("name", std::string());
                    c.arguments = jc.value("arguments", std::string("{}"));
                    m.tool_calls.push_back(std::move(c));
                }
            }
            chat.messages.push_back(std::move(m));
        }
    }
    if (j.contains("tools") && j["tools"].is_array()) {
        for (const auto& jt : j["tools"]) {
            if (!jt.is_object()) continue;
            ToolSpec t;
            t.name        = jt.value("name", std::string());
            t.description = jt.value("description", std::string());
            if (jt.contains("parameters")) {
                t.parameters = nlohmann::ordered_json::parse(jt["parameters"].dump(), nullptr, false);
            }
            chat.tools.push_back(std::move(t));
        }
    }
    return true;
}

}  // namespace

nlohmann::json snapshot_info_json(const SnapshotInfo& info) {
    return nlohmann::json{{"id", info.id},
                          {"object", "response.snapshot"},
                          {"response_id", info.response_id},
                          {"session", info.session.empty() ? nlohmann::json(nullptr)
                                                           : nlohmann::json(info.session)},
                          {"lane", info.lane},
                          {"slot", info.slot},
                          {"prompt_tokens", info.prompt_tokens},
                          {"output_tokens", info.output_tokens},
                          {"bytes", info.bytes},
                          {"kv_bytes", info.kv_bytes},
                          {"kv_captured", info.kv_captured},
                          {"persisted", info.persisted},
                          {"created_at", info.created_at},
                          {"pinned_at", info.pinned_at}};
}

std::string sha256_hex(std::string_view bytes) { return lgc::sha256_hex(bytes); }

ResponseStore::ResponseStore(Limits limits) : limits_(limits) {}

void ResponseStore::sweep(int64_t now) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (limits_.ttl_s <= 0) return;
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (!it->second->pinned && now - it->second->last_used > limits_.ttl_s)
            it = entries_.erase(it);
        else
            ++it;
    }
}

void ResponseStore::evict_lane_locked(int lane, int64_t) {
    if (limits_.entries <= 0) return;
    for (;;) {
        int      count = 0;
        uint64_t bytes = 0;
        for (const auto& [id, e] : entries_) {
            if (e->lane != lane || e->pinned) continue;
            ++count;
            bytes += e->bytes;
        }
        if (count <= limits_.entries && bytes <= limits_.bytes) return;

        // Evict unpinned background entries before interactive entries so
        // side-requests (naming/compaction) never evict active sessions.
        std::shared_ptr<StoredResponse> victim_bg;
        std::shared_ptr<StoredResponse> victim_fg;
        for (const auto& [id, e] : entries_) {
            if (e->lane != lane || e->pinned) continue;
            auto& slot_v = e->background ? victim_bg : victim_fg;
            // LRU by the store's monotonic use order: the wall clock has
            // one-second resolution, so three puts in one second would tie.
            if (!slot_v || e->use_seq < slot_v->use_seq) slot_v = e;
        }
        auto& oldest = victim_bg ? victim_bg : victim_fg;
        if (!oldest) return;
        entries_.erase(oldest->id);
    }
}

void ResponseStore::put(std::shared_ptr<StoredResponse> entry) {
    if (!entry || limits_.entries <= 0) return;   // R4: retention disabled
    if (entry->prefix_hash.empty() && !entry->prompt.empty())
        entry->prefix_hash = sha256_hex(entry->prompt);
    entry->bytes     = entry_bytes(*entry);
    entry->last_used = now_seconds_store();

    std::lock_guard<std::mutex> guard(mutex_);
    const int64_t now = entry->last_used;
    if (limits_.ttl_s > 0) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (!it->second->pinned && now - it->second->last_used > limits_.ttl_s)
                it = entries_.erase(it);
            else
                ++it;
        }
    }
    const int lane = entry->lane;
    entry->use_seq = ++use_counter_;
    entries_[entry->id] = std::move(entry);
    evict_lane_locked(lane, now);
}

std::shared_ptr<StoredResponse> ResponseStore::get(const std::string& id, int lane) {
    if (limits_.entries <= 0) return nullptr;   // R4: nothing is retained
    std::lock_guard<std::mutex> guard(mutex_);
    const int64_t               now = now_seconds_store();
    if (limits_.ttl_s > 0) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (!it->second->pinned && now - it->second->last_used > limits_.ttl_s)
                it = entries_.erase(it);
            else
                ++it;
        }
    }
    auto it = entries_.find(id);
    if (it == entries_.end()) return nullptr;
    if (it->second->lane != lane) return nullptr;   // wrong lane: not found
    it->second->last_used = now;
    it->second->use_seq   = ++use_counter_;
    return it->second;
}

void ResponseStore::erase(const std::string& id) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = entries_.find(id);
    if (it == entries_.end()) return;
    // Pinned snapshots survive automatic continuation eviction; only explicit
    // DELETE /v1/responses/{id}/snapshot drops them.
    if (it->second->pinned) return;
    entries_.erase(it);
}

std::shared_ptr<StoredResponse> ResponseStore::find_stored_any(const std::string& id) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : it->second;
}

void ResponseStore::begin_in_flight(std::shared_ptr<InFlightResponse> entry) {
    if (!entry) return;
    std::lock_guard<std::mutex> guard(mutex_);
    in_flight_[entry->id] = std::move(entry);
}

std::shared_ptr<InFlightResponse> ResponseStore::find_in_flight(const std::string& id) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = in_flight_.find(id);
    return it == in_flight_.end() ? nullptr : it->second;
}

void ResponseStore::end_in_flight(const std::string& id) {
    std::lock_guard<std::mutex> guard(mutex_);
    in_flight_.erase(id);
}

int ResponseStore::entries() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return static_cast<int>(entries_.size());
}

int ResponseStore::snapshot_count() const {
    std::lock_guard<std::mutex> guard(mutex_);
    int n = 0;
    for (const auto& [id, e] : entries_)
        if (e->pinned) ++n;
    return n;
}

void ResponseStore::set_persist_dir(const std::string& dir) {
    std::lock_guard<std::mutex> guard(mutex_);
    persist_dir_ = dir;
}

bool ResponseStore::persist_snapshot_locked(const StoredResponse& e, std::string* error) const {
    if (persist_dir_.empty()) return false;
    if (!safe_response_filename(e.id)) {
        if (error) *error = "response id is not a safe snapshot filename";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(persist_dir_, ec);
    if (ec) {
        if (error) *error = "could not create responses dir: " + ec.message();
        return false;
    }
    const fs::path base = fs::path(persist_dir_) / e.id;
    const fs::path kv_path = base.string() + ".kv";
    const fs::path kv_tmp  = base.string() + ".kv.tmp";
    const bool has_kv = e.kv_state && !e.kv_state->empty();
    if (has_kv) {
        std::ofstream kvf(kv_tmp, std::ios::binary | std::ios::trunc);
        if (!kvf) {
            if (error) *error = "could not open snapshot kv file for writing";
            return false;
        }
        kvf.write(reinterpret_cast<const char*>(e.kv_state->data()),
                  static_cast<std::streamsize>(e.kv_state->size()));
        kvf.close();
        if (!kvf) {
            fs::remove(kv_tmp, ec);
            if (error) *error = "could not write snapshot kv file";
            return false;
        }
        fs::rename(kv_tmp, kv_path, ec);
        if (ec) {
            fs::remove(kv_tmp, ec);
            if (error) *error = "could not commit snapshot kv file: " + ec.message();
            return false;
        }
    } else {
        fs::remove(kv_path, ec);
    }

    nlohmann::json doc = {{"v", 1},
                          {"id", e.id},
                          {"snapshot_id", e.snapshot_id},
                          {"created_at", e.created_at},
                          {"completed_at", e.completed_at},
                          {"pinned_at", e.pinned_at},
                          {"status", e.status},
                          {"lane", e.lane},
                          {"slot", e.slot},
                          {"previous_response_id", e.previous_response_id},
                          {"session", e.session},
                          {"background", e.background},
                          {"prompt_tokens", e.prompt_tokens},
                          {"prompt_ids", e.prompt_ids},
                          {"output_ids", e.output_ids},
                          {"output_text", e.output_text},
                          {"output_ids_complete", e.output_ids_complete},
                          {"prompt_truncated", e.prompt_truncated},
                          {"prompt", e.prompt},
                          {"prefix_hash", e.prefix_hash},
                          {"renderer_hash", e.renderer_hash},
                          {"output_items", e.output_items},
                          {"usage", e.usage},
                          {"error", e.error},
                          {"incomplete_details", e.incomplete_details},
                          {"chat", serialize_chat_request(e.chat)},
                          {"kv_tokens", e.kv_tokens},
                          {"has_kv", has_kv}};
    const fs::path json_path = base.string() + ".json";
    const fs::path json_tmp  = base.string() + ".json.tmp";
    std::ofstream jf(json_tmp, std::ios::binary | std::ios::trunc);
    if (!jf) {
        if (error) *error = "could not open snapshot metadata file for writing";
        return false;
    }
    const std::string text = doc.dump();
    jf.write(text.data(), static_cast<std::streamsize>(text.size()));
    jf.close();
    if (!jf) {
        fs::remove(json_tmp, ec);
        if (error) *error = "could not write snapshot metadata file";
        return false;
    }
    fs::rename(json_tmp, json_path, ec);
    if (ec) {
        fs::remove(json_tmp, ec);
        if (error) *error = "could not commit snapshot metadata file: " + ec.message();
        return false;
    }
    return true;
}

void ResponseStore::remove_persisted_files(const std::string& response_id) const {
    if (persist_dir_.empty() || !safe_response_filename(response_id)) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base = fs::path(persist_dir_) / response_id;
    fs::remove(base.string() + ".json", ec);
    fs::remove(base.string() + ".kv", ec);
}

int ResponseStore::load_persisted_snapshots() {
    namespace fs = std::filesystem;
    std::lock_guard<std::mutex> guard(mutex_);
    if (persist_dir_.empty() || limits_.entries <= 0) return 0;
    std::error_code ec;
    if (!fs::exists(persist_dir_, ec) || !fs::is_directory(persist_dir_, ec)) return 0;

    int loaded = 0;
    for (const auto& dir_ent : fs::directory_iterator(persist_dir_, ec)) {
        if (ec) break;
        if (!dir_ent.is_regular_file()) continue;
        if (dir_ent.path().extension() != ".json") continue;
        std::ifstream jf(dir_ent.path(), std::ios::binary);
        if (!jf) continue;
        nlohmann::json doc = nlohmann::json::parse(jf, nullptr, false);
        if (doc.is_discarded() || !doc.is_object()) continue;
        const std::string id = doc.value("id", std::string());
        if (!safe_response_filename(id)) continue;

        auto e = std::make_shared<StoredResponse>();
        e->id                   = id;
        e->snapshot_id          = doc.value("snapshot_id", "snap-" + id);
        e->created_at           = doc.value("created_at", int64_t{0});
        e->completed_at         = doc.value("completed_at", int64_t{0});
        e->pinned_at            = doc.value("pinned_at", e->created_at);
        e->status               = doc.value("status", std::string("completed"));
        e->lane                 = doc.value("lane", -1);
        e->slot                 = doc.value("slot", -1);
        e->previous_response_id = doc.value("previous_response_id", std::string());
        e->session              = doc.value("session", std::string());
        e->background           = doc.value("background", false);
        e->prompt_tokens        = doc.value("prompt_tokens", 0);
        if (doc.contains("prompt_ids") && doc["prompt_ids"].is_array())
            e->prompt_ids = doc["prompt_ids"].get<std::vector<int>>();
        if (doc.contains("output_ids") && doc["output_ids"].is_array())
            e->output_ids = doc["output_ids"].get<std::vector<int>>();
        e->output_text         = doc.value("output_text", std::string());
        e->output_ids_complete = doc.value("output_ids_complete", false);
        e->prompt_truncated    = doc.value("prompt_truncated", false);
        e->prompt              = doc.value("prompt", std::string());
        e->prefix_hash         = doc.value("prefix_hash", std::string());
        e->renderer_hash       = doc.value("renderer_hash", std::string());
        if (doc.contains("output_items") && doc["output_items"].is_array())
            e->output_items = doc["output_items"];
        if (doc.contains("usage")) e->usage = doc["usage"];
        if (doc.contains("error")) e->error = doc["error"];
        if (doc.contains("incomplete_details")) e->incomplete_details = doc["incomplete_details"];
        if (doc.contains("chat")) deserialize_chat_request(doc["chat"], e->chat);
        if (doc.contains("kv_tokens") && doc["kv_tokens"].is_array())
            e->kv_tokens = doc["kv_tokens"].get<std::vector<int>>();

        if (doc.value("has_kv", false)) {
            const fs::path kv_path = (fs::path(persist_dir_) / id).string() + ".kv";
            std::ifstream  kvf(kv_path, std::ios::binary | std::ios::ate);
            if (kvf) {
                const auto sz = kvf.tellg();
                if (sz > 0) {
                    auto buf = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(sz));
                    kvf.seekg(0);
                    if (kvf.read(reinterpret_cast<char*>(buf->data()), sz))
                        e->kv_state = std::move(buf);
                }
            }
        }
        e->pinned    = true;
        e->persisted = true;
        e->bytes     = entry_bytes(*e);
        e->last_used = now_seconds_store();
        e->use_seq   = ++use_counter_;
        entries_[e->id] = std::move(e);
        ++loaded;
    }
    return loaded;
}

std::optional<SnapshotInfo> ResponseStore::pin_snapshot(
    const std::string& response_id,
    std::shared_ptr<const std::vector<uint8_t>> kv_state,
    std::vector<int> kv_tokens,
    std::string* error) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto it = entries_.find(response_id);
    if (it == entries_.end()) return std::nullopt;
    StoredResponse& e = *it->second;
    e.pinned          = true;
    if (e.snapshot_id.empty()) e.snapshot_id = "snap-" + e.id;
    e.pinned_at = now_seconds_store();
    e.last_used = e.pinned_at;
    e.use_seq   = ++use_counter_;
    if (kv_state && !kv_state->empty()) {
        e.kv_state  = std::move(kv_state);
        e.kv_tokens = std::move(kv_tokens);
    }
    if (!persist_dir_.empty()) {
        e.persisted = persist_snapshot_locked(e, error);
    } else {
        e.persisted = false;
    }
    return make_snapshot_info(e);
}

std::vector<SnapshotInfo> ResponseStore::list_snapshots() const {
    std::lock_guard<std::mutex> guard(mutex_);
    std::vector<SnapshotInfo> out;
    for (const auto& [id, e] : entries_) {
        if (!e->pinned) continue;
        out.push_back(make_snapshot_info(*e));
    }
    std::sort(out.begin(), out.end(), [](const SnapshotInfo& a, const SnapshotInfo& b) {
        if (a.pinned_at != b.pinned_at) return a.pinned_at < b.pinned_at;
        return a.response_id < b.response_id;
    });
    return out;
}

std::optional<SnapshotInfo> ResponseStore::drop_snapshot(const std::string& id_or_response_id) {
    std::lock_guard<std::mutex> guard(mutex_);
    std::shared_ptr<StoredResponse> target;
    auto it = entries_.find(id_or_response_id);
    if (it != entries_.end() && it->second->pinned) {
        target = it->second;
    } else {
        for (const auto& [id, e] : entries_) {
            if (e->pinned && e->snapshot_id == id_or_response_id) {
                target = e;
                break;
            }
        }
    }
    if (!target) return std::nullopt;
    const SnapshotInfo info = make_snapshot_info(*target);
    if (target->persisted) remove_persisted_files(target->id);
    target->pinned    = false;
    target->persisted = false;
    target->snapshot_id.clear();
    target->pinned_at = 0;
    target->kv_state.reset();
    target->kv_tokens.clear();
    const int lane = target->lane;
    evict_lane_locked(lane, now_seconds_store());
    return info;
}

uint64_t ResponseStore::bytes() const {
    std::lock_guard<std::mutex> guard(mutex_);
    uint64_t n = 0;
    for (const auto& [id, e] : entries_) n += e->bytes;
    return n;
}

ResponseStore::Limits ResponseStore::limits() const { return limits_; }

bool will_remember(const Context& ctx, const PreparedResponse& prep) {
    return prep.req.store && ctx.responses && ctx.responses->limits().entries > 0;
}

void remember(const Context& ctx, const PreparedResponse& prep,
              const nlohmann::json& resource, int slot, const OutputIds& out) {
    if (!will_remember(ctx, prep) || !resource.is_object()) return;
    auto e = std::make_shared<StoredResponse>();
    e->id        = resource.value("id", "");
    e->created_at = resource.value("created_at", 0);
    if (resource.contains("completed_at") && resource["completed_at"].is_number())
        e->completed_at = resource["completed_at"].get<int64_t>();
    e->status = resource.value("status", "completed");
    e->lane   = prep.chat.lane;
    e->slot   = slot;
    e->previous_response_id = prep.req.has_previous_response_id ? prep.req.previous_response_id : "";
    e->session    = prep.req.has_session ? prep.req.session : "";
    e->background = prep.background_priority;
    // The input half only: the continuation rebuilds the assistant turn from
    // output_items (message text and function_call items).
    e->chat         = prep.chat.req;
    e->output_items = resource.contains("output") ? resource["output"] : nlohmann::json::array();
    e->prompt_tokens = prep.chat.prompt_tokens;
    // docs/campaigns/feyntalk.md "Stored output_ids" (on tag qfndev-history): the ids of the prompt this turn served (the
    // route's one tokenisation, or explicit ids) and the ids it emitted
    e->prompt_ids          = prep.chat.input.prompt_ids.empty() ? prep.chat.input.prompt_ids_text
                                                                : prep.chat.input.prompt_ids;
    e->output_ids_complete = out.complete;
    e->output_ids          = out.ids;
    e->output_text         = out.text;
    e->prompt_truncated    = prep.chat.truncation.blocks_dropped > 0;
    e->prompt        = prep.chat.input.prompt;
    // feyntalk W3.5: a truncated turn served a prompt with replayed reasoning
    // dropped, while e->chat keeps the full history. The continuation re-renders
    // the FULL history and drops reasoning again under its own truncation
    // field, so the prefix check compares render(e->chat); the hash is taken
    // over that full render, not over the served (truncated) prompt.
    e->prefix_hash   = prep.chat.truncation.blocks_dropped > 0
                           ? sha256_hex(ctx.backend->render_chat(e->chat))
                           : sha256_hex(e->prompt);
    e->usage         = resource.contains("usage") ? resource["usage"] : nlohmann::json(nullptr);
    e->error         = resource.contains("error") ? resource["error"] : nlohmann::json(nullptr);
    e->incomplete_details = resource.contains("incomplete_details") ? resource["incomplete_details"]
                                                                    : nlohmann::json(nullptr);
    ctx.responses->put(std::move(e));
}

void evict_continuation(const Context& ctx, const std::string& id) {
    if (!ctx.responses || id.empty()) return;
    ctx.responses->erase(id);
}

}  // namespace lgc::api
