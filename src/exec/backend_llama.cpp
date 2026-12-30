// The libllama executor (since 0.5.3). The GGUF is
// the model; ggml's OpenCL backend runs it on the Arc card (each Arc card is
// its own OpenCL platform under the NEO driver). arcint keeps the server,
// the chat template rendering, the sampler, stop handling and the lanes;
// llama.cpp keeps the weights, the tokenizer, the attention KV and the
// recurrent (gated delta-net) state, one sequence per lane.
#include "exec/backend.h"
#include "exec/embd_normalize.h"   // the served vector's norm (--embd-normalize)
#include "exec/ftrace_phase.h"
#include "exec/tokenize-once.h"
#include "core/renderer_material.h"
#include "exec/mtp_capture.h"   // the MTP head-fit capture (off by default, ARCINT_MTP_CAPTURE)
#include "exec/mtp_trace.h"   // the MTP window trace (off by default, ARCINT_MTP_TRACE)
#include "exec/state_trace.h"  // speculative bookkeeping trace (off by default, ARCINT_STATE_TRACE=1)
#include "exec/mtp_head_file.h"   // a head file without output.weight needs --llama-mtp-vocab
#include "exec/slot_loan.h"
#include "core/admission.h"
#include "core/spill_guard.h"
#include "core/dory.h"
#include "core/prefix_reuse.h"
#include "core/qwen35_loop.h"
#include "core/nanbeige.h"
#include "core/neutrino2.h"
#include "core/swa_window.h"
#include "exec/kv_prefix.h"
#include "exec/spec_watchdog.h"   // the drafter watchdog rule (exec/spec_watchdog.h)
#include "exec/lane_guard.h"
#include "core/markers.h"

#ifdef ARCINT_LLAMA

#include <gguf.h>
#include <llama.h>
#ifdef ARCINT_LLAMA_SYCL
#include "ggml-sycl.h"
#else
#include "ggml-opencl.h"
#endif
#include "ggml.h"
#include "ggml-backend.h"
#include "exec/kv_stream_refusal.h"
#include <llama-ext.h>   // llama_expert_route_trace_flush (contrib/llama.cpp 0069)

#ifdef ARCINT_MTMD
#include <mtmd.h>
#include <mtmd-helper.h>
// stb_image's header-only probe, compiled into libmtmd (mtmd-helper.cpp defines
// STB_IMAGE_IMPLEMENTATION, not STB_IMAGE_STATIC): the image's size from its
// header, before anything is decoded.
extern "C" int stbi_info_from_memory(unsigned char const* buffer, int len, int* x, int* y, int* comp);
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <optional>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <minja/chat-template.hpp>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "config.h"
#include "core/reasoning.h"
#include "core/sampler.h"
#include "exec/bytes.h"   // Bytes: a checkpoint's state, allocated and not written
#include "exec/chat_json.h"
#include "exec/llama_layer_split.h"
#ifdef ARCINT_LLAMA_SYCL
#include "exec/sycl_card_select.h"
#else
#include "exec/opencl_card_select.h"
#endif
#include "exec/dory_loop_draft_plan.h"
#include "exec/llama_spec.h"
#include "exec/dspark_ring.h"   // dspark_shortlist_resolve
#include "exec/llama_toolgrammar.h"
#include "exec/logits_argmax_scope.h"   // the argmax-only flag of one decode call
#include "exec/mask_dev.h"   // the masked device argmax rule (ARCINT_MASK_DEV)
#include "exec/spec_depth.h"   // --llama-mtp-depth-max
#include "exec/verify_walk.h"
#include "util/log.h"
#include "util/utf8.h"

namespace lgc {

namespace {

// The tensor names of a head file, header only: no tensor data is read, no model is loaded.
MtpHeadFile probe_mtp_head_file(const std::string& path) {
    gguf_context* g = gguf_init_from_file(path.c_str(), gguf_init_params{ /*no_alloc=*/true, nullptr });
    if (g == nullptr) throw std::runtime_error(log::format("cannot read %s", path.c_str()));
    std::vector<std::string> names;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) names.emplace_back(gguf_get_tensor_name(g, i));
    const int64_t ka = gguf_find_key(g, "general.architecture");
    const std::string arch = ka >= 0 ? gguf_get_val_str(g, ka) : std::string();
    gguf_free(g);
    MtpHeadFile f = mtp_head_file_from_names(names);
    f.arch        = arch;
    return f;
}

}  // namespace
namespace {

using json = nlohmann::json;

// feyntalk W6a: the material carries every token's piece as base64, so the
// gateway detokenises without SPM/BPE marker logic. A standard-alphabet
// encoder, no dependency.
std::string base64_encode(std::string_view bytes) {
    static const char* alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 3 <= bytes.size(); i += 3) {
        const unsigned b0 = static_cast<unsigned char>(bytes[i]);
        const unsigned b1 = static_cast<unsigned char>(bytes[i + 1]);
        const unsigned b2 = static_cast<unsigned char>(bytes[i + 2]);
        out.push_back(alpha[b0 >> 2]);
        out.push_back(alpha[((b0 & 0x3) << 4) | (b1 >> 4)]);
        out.push_back(alpha[((b1 & 0xf) << 2) | (b2 >> 6)]);
        out.push_back(alpha[b2 & 0x3f]);
    }
    const size_t rest = bytes.size() - i;
    if (rest == 1) {
        const unsigned b0 = static_cast<unsigned char>(bytes[i]);
        out.push_back(alpha[b0 >> 2]);
        out.push_back(alpha[(b0 & 0x3) << 4]);
        out += "==";
    } else if (rest == 2) {
        const unsigned b0 = static_cast<unsigned char>(bytes[i]);
        const unsigned b1 = static_cast<unsigned char>(bytes[i + 1]);
        out.push_back(alpha[b0 >> 2]);
        out.push_back(alpha[((b0 & 0x3) << 4) | (b1 >> 4)]);
        out.push_back(alpha[(b1 & 0xf) << 2]);
        out.push_back('=');
    }
    return out;
}

// The encoder half of the material (D4): the GGUF's raw token strings, the
// merges, the token types and the pre-tokeniser rule. W6f's Python encoder
// needs all four; nothing in W6a reads them. A key the artifact lacks stays an
// empty array — SPM vocabularies carry no merges — and the load does not fail
// on it.
json read_encode_material(const std::string& gguf_path, const llama_vocab* vocab) {
    json enc = {{"tokens", json::array()}, {"merges", json::array()},
                {"token_types", json::array()}, {"pre", ""},
                {"add_bos", llama_vocab_get_add_bos(vocab)}, {"special_text", json::object()}};
    switch (llama_vocab_type(vocab)) {
        case LLAMA_VOCAB_TYPE_BPE:    enc["model"] = "bpe";    break;
        case LLAMA_VOCAB_TYPE_SPM:    enc["model"] = "spm";    break;
        case LLAMA_VOCAB_TYPE_WPM:    enc["model"] = "wpm";    break;
        case LLAMA_VOCAB_TYPE_UGM:    enc["model"] = "ugm";    break;
        case LLAMA_VOCAB_TYPE_RWKV:   enc["model"] = "rwkv";   break;
        case LLAMA_VOCAB_TYPE_PLAMO2: enc["model"] = "plamo2"; break;
        case LLAMA_VOCAB_TYPE_PLAMO3: enc["model"] = "plamo3"; break;
        default:                      enc["model"] = "none";   break;
    }
    gguf_context* g = gguf_init_from_file(gguf_path.c_str(), gguf_init_params{/*no_alloc=*/true, nullptr});
    if (g == nullptr) return enc;   // the model loaded, so this is a read-only miss
    auto read_strs = [&](const char* key, json& out) {
        const int64_t k = gguf_find_key(g, key);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(g, k) != GGUF_TYPE_STRING) return;
        const size_t n = gguf_get_arr_n(g, k);
        for (size_t i = 0; i < n; ++i) out.push_back(gguf_get_arr_str(g, k, i));
    };
    read_strs("tokenizer.ggml.tokens", enc["tokens"]);
    read_strs("tokenizer.ggml.merges", enc["merges"]);
    {
        const int64_t k = gguf_find_key(g, "tokenizer.ggml.token_type");
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(g, k) == GGUF_TYPE_INT32) {
            const size_t n = gguf_get_arr_n(g, k);
            const int32_t* d = static_cast<const int32_t*>(gguf_get_arr_data(g, k));
            for (size_t i = 0; i < n; ++i) enc["token_types"].push_back(d[i]);
        }
    }
    {
        const int64_t k = gguf_find_key(g, "tokenizer.ggml.pre");
        if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING)
            enc["pre"] = gguf_get_val_str(g, k);
    }
    gguf_free(g);
    // The special tokens' literal text, for a tokenizer that has to turn the
    // template's plain-text markers back into ids on the encode side.
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const enum llama_token_attr attr = llama_vocab_get_attr(vocab, id);
        if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) continue;
        const char* text = llama_vocab_get_text(vocab, id);
        if (text != nullptr && *text != '\0') enc["special_text"][text] = id;
    }
    return enc;
}

#ifdef ARCINT_MTMD
// A standard-alphabet base64 decoder for the data: URIs the image parts carry.
// Whitespace is tolerated; any other non-alphabet character fails.
bool base64_decode(std::string_view text, std::vector<unsigned char>& out) {
    static const char* alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    int vals[256];
    std::fill(std::begin(vals), std::end(vals), -1);
    for (int i = 0; i < 64; ++i) vals[static_cast<unsigned char>(alpha[i])] = i;
    int acc = 0, bits = 0;
    for (char c : text) {
        if (c == '=') break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        const int v = vals[static_cast<unsigned char>(c)];
        if (v < 0) return false;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<unsigned char>((acc >> bits) & 0xff));
        }
    }
    return true;
}

// An `image_url` as the OpenAI shape carries it: a data: URI or a local file
// path. Remote http(s) URLs are not served yet (the gate uses data: URIs);
// the bytes stb_image accepts are returned.
bool read_image_url(const std::string& url, std::vector<unsigned char>& out, std::string& err) {
    if (url.rfind("data:", 0) == 0) {
        const size_t at = url.find(";base64,");
        if (at == std::string::npos || url.find("image/", 5) != 5) {
            err = "image_url: a data URI must be image/*;base64,...";
            return false;
        }
        if (!base64_decode(std::string_view(url).substr(at + 8), out)) {
            err = "image_url: base64 decode failed";
            return false;
        }
        return !out.empty();
    }
    // Only data: URIs. A local path would let any client of a unit that
    // listens on the LAN read files of the host (and learn which exist), and a
    // remote URL would make the server fetch for the client: both refused.
    err = "image_url: only data:image/...;base64 URIs are served (no file paths, no remote URLs)";
    return false;
}

// The image limits of one request: at most this many images, each at most
// this many pixels by its header (read before the decode, so a small file
// that inflates cannot exhaust the host's memory).
constexpr size_t   kMaxImages      = 8;
constexpr uint64_t kMaxImagePixels = 4096ull * 4096ull;

// How many media markers the rendered prompt holds; mtmd_tokenize wants one
// bitmap each, and a mismatch is the commonest client error.
size_t marker_count(std::string_view s) {
    const size_t mlen = std::strlen(kMediaMarker);
    size_t       n    = 0;
    for (size_t at = 0;;) {
        at = s.find(kMediaMarker, at);
        if (at == std::string_view::npos) break;
        ++n;
        at += mlen;
    }
    return n;
}
#endif

// --llama-kv's names (config.cpp admits only these)
ggml_type kv_type(const std::string& t) {
    return t == "q8_0" ? GGML_TYPE_Q8_0 : t == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;   // q4_0: V only
}

// The pooling type, under a name this TU can spell: llama.h declares `enum
// llama_pooling_type` at file scope and, further down, the function
// `llama_pooling_type(ctx)` -- in C++ the function's name hides the enum's, so
// the bare spelling is a value here and not a type (llama.cpp's own C++ only
// ever calls the function, never names the type). The elaborated form names the
// same type in this tree and in upstream's.
using llama_pooling_t = enum llama_pooling_type;

// --pooling as the context takes it (config.h's pooling). An empty value is
// llama.cpp's UNSPECIFIED: the artifact's own metadata decides, and a GGUF with
// no pooling key lands on NONE (llama-context.cpp's cparams from params).
// llama.cpp's `rank` is not reachable from the flag: it is the reranking
// endpoint's pooling, which arcint does not serve (config.cpp refuses it).
llama_pooling_t pooling_of(const std::string& p) {
    if (p == "none") return LLAMA_POOLING_TYPE_NONE;
    if (p == "mean") return LLAMA_POOLING_TYPE_MEAN;
    if (p == "cls")  return LLAMA_POOLING_TYPE_CLS;
    if (p == "last") return LLAMA_POOLING_TYPE_LAST;
    return LLAMA_POOLING_TYPE_UNSPECIFIED;
}

// The name /props publishes for the pooling the context actually runs.
const char* pooling_name(llama_pooling_t t) {
    switch (t) {
        case LLAMA_POOLING_TYPE_NONE: return "none";
        case LLAMA_POOLING_TYPE_MEAN: return "mean";
        case LLAMA_POOLING_TYPE_CLS:  return "cls";
        case LLAMA_POOLING_TYPE_LAST: return "last";
        case LLAMA_POOLING_TYPE_RANK: return "rank";
        default:                      return "unspecified";
    }
}

// contrib/llama.cpp 0209 (the OpenCL q8_0 / q4_0 write through a view) in the llama
// tree this binary was built against, found at configure; core/swa_window.h keeps
// the q8_0 / q4_0 sliding-window checkpoints off without it. The SYCL backend has
// no such defect (its set_tensor is a plain byte copy at tensor->data + offset and
// ggml_new_tensor_impl folds the view's offset into tensor->data) and its configure
// check asserts both halves of that, so a SYCL build against a verified tree sets
// the same define and restores the q8_0 / q4_0 sliding-window checkpoints too.
// ARCINT_ASSUME_KV_VIEW_WRITES is a red-case build's (a tree without the view
// write that restores anyway, to show what the refusal prevents), never a served one
#if defined(ARCINT_LLAMA_KV_VIEW_WRITES) || defined(ARCINT_ASSUME_KV_VIEW_WRITES)
constexpr bool kKvViewWrites = true;
#else
constexpr bool kKvViewWrites = false;
#endif

// The backend this binary was built against, for the log lines and /props that name
// the view-write path (the same label the placement line uses).
#ifdef ARCINT_LLAMA_SYCL
constexpr const char* kBackendLabel = "SYCL";
#else
constexpr const char* kBackendLabel = "OpenCL";
#endif

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

// The request's cancellation at a boundary. The stop flag first: a SIGTERM or
// SIGINT ends every running request at its next token or ubatch boundary, so a
// clean exit does not wait out a long prefill (DESIGN §3.7).
bool stop_requested(const GenerationInput& in) {
    return in.stop != nullptr && in.stop->load(std::memory_order_relaxed);
}

// Why an Abort: the stop flag is checked first, so a SIGTERM is not logged as
// a gone client (the card showed "aborted: client gone" on SIGTERM).
AbortCause abort_cause_of(const GenerationInput& in) {
    // The stop flag first (a SIGTERM is not logged as a gone client), then a
    // cancel-by-id flag (the campaign's W4 seam; the route also ORs it into the
    // peer closure, so the boundary checks see it), then the closed peer.
    if (stop_requested(in)) return AbortCause::StopSignal;
    if (in.cancel && in.cancel->load(std::memory_order_relaxed)) return AbortCause::Cancelled;
    return AbortCause::ClientGone;
}

// The tokens a cancelled prefill actually prefilled: the `have` growth over
// the restored prefix, so the slot line does not report the whole prompt.
int prefilled_so_far(const std::vector<int>& have, size_t from) {
    return static_cast<int>(have.size() > from ? have.size() - from : 0);
}

// Whether the client's connection is gone, checked at most every 0.5 s of wall
// time: the probe peeks the socket (cpp-httplib's is_socket_alive), so nothing
// is written to find out. A prefill checks it at every ubatch boundary instead
// of by time -- one decode call cannot be interrupted -- and a phase that
// writes nothing for minutes (a long prompt, a buffered tool call) would
// otherwise not see the close at all.
constexpr double kPeerCheckSeconds = 0.5;
bool peer_gone(const GenerationInput& in, clock_type::time_point& last_check) {
    if (!in.peer_alive) return false;
    const clock_type::time_point now = clock_type::now();
    if (std::chrono::duration<double>(now - last_check).count() < kPeerCheckSeconds) return false;
    last_check = now;
    return !in.peer_alive();
}

// The KV stream's start probe (I5): one paged FLASH_ATTN_EXT node at the agent's
// geometry, asked of the first GPU device through supports_op. The node is the one
// llama_kv_cache builds -- 0119's page table, 0122's kernel -- so the answer is the
// answer the graph will get. No allocation: the tensors live in a no_alloc context.
static bool kv_stream_probe(int64_t n_head_kv, int64_t n_head, int64_t rows) {
    ggml_init_params ip = { /*.mem_size =*/ 8*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) return false;

    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256*n_head_kv, 256);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256*n_head_kv, 256);
    ggml_tensor * k4 = ggml_view_4d(ctx, k, 256, 256, n_head_kv, 1, k->nb[1], ggml_row_size(k->type, 256), ggml_nbytes(k), 0);
    ggml_tensor * v4 = ggml_view_4d(ctx, v, 256, 256, n_head_kv, 1, v->nb[1], ggml_row_size(v->type, 256), ggml_nbytes(v), 0);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, rows, n_head, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 256, rows, 1, 1);
    ggml_tensor * pages = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k4, v4, mask, 1.0f/std::sqrt(256.0f), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_pages(fa, pages, 0, 256, nullptr, nullptr);

    bool ok = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        ok = ggml_backend_dev_supports_op(dev, fa);
        break;
    }
    ggml_free(ctx);
    return ok;
}

// llama.cpp names OpenCL devices GPUOpenCL, GPUOpenCL1, ...; the logs name
// the card (its description) instead
const char* card_desc(const char* dev_name) {
    ggml_backend_dev_t d = dev_name != nullptr ? ggml_backend_dev_by_name(dev_name) : nullptr;
    return d != nullptr ? ggml_backend_dev_description(d) : (dev_name != nullptr ? dev_name : "?");
}

// The GGUF's general.architecture, read from the header before any load; empty when unreadable.
std::string gguf_architecture(const std::string& path) {
    gguf_context* g = gguf_init_from_file(path.c_str(), gguf_init_params{ /*no_alloc=*/true, nullptr });
    if (g == nullptr) return {};
    std::string   arch;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) arch = gguf_get_val_str(g, ka);
    gguf_free(g);
    return arch;
}

// The GGUF's <arch>.block_count (MTP layers included): llama.cpp's layer
// split places that many layers and the output; -1 when unreadable. `nextn`
// gets <arch>.nextn_predict_layers (0 when absent).
int gguf_block_count(const std::string& path, int* nextn = nullptr) {
    gguf_context* g = gguf_init_from_file(path.c_str(), gguf_init_params{ /*no_alloc=*/true, nullptr });
    if (g == nullptr) return -1;
    int           n  = -1;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) {
        const std::string arch = gguf_get_val_str(g, ka);
        auto int_of = [g](int64_t k) {
            switch (gguf_get_kv_type(g, k)) {
                case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(g, k));
                case GGUF_TYPE_INT32:  return static_cast<int>(gguf_get_val_i32(g, k));
                case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(g, k));
                default:               return -1;
            }
        };
        const int64_t kb = gguf_find_key(g, (arch + ".block_count").c_str());
        if (kb >= 0) n = int_of(kb);
        if (nextn != nullptr) {
            const int64_t kn = gguf_find_key(g, (arch + ".nextn_predict_layers").c_str());
            *nextn           = kn >= 0 ? std::max(0, int_of(kn)) : 0;
        }
    }
    gguf_free(g);
    return n;
}

// The target model's load: libllama logs one "<buffer> model buffer size = X MiB" line per weight
// buffer (load_tensors), the only place it says how much of the file went to the card. The Dory
// forecast reads its weight term from those lines (core/dory.h); captured on the loading thread only.
thread_local std::string* g_model_buffer_capture = nullptr;

void route_llama_log(ggml_log_level level, const char* text, void*) {
    std::string s(text != nullptr ? text : "");
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (s.empty()) return;
    if (g_model_buffer_capture != nullptr && s.find(" model buffer size =") != std::string::npos)
        g_model_buffer_capture->append(s).append("\n");
    if (level == GGML_LOG_LEVEL_ERROR) log::error("llama", "%s", s.c_str());
    else if (level == GGML_LOG_LEVEL_WARN) log::warn("llama", "%s", s.c_str());
    else log::verbose("llama", "%s", s.c_str());
}

#ifdef ARCINT_MTMD
// --tts-gen-device (docs/speech-service.md, docs/campaigns/
// qwen3tts-card-real-time.md): libmtmd's clip_init logs one
// "CLIP using <backend> backend" line per clip context it builds (clip.cpp).
// Capture those lines while mtmd_init_from_file runs and check that the
// placement the flag asked for actually landed. The red switch
// ARCINT_TTS_GEN_FORCE_GPU=1 negates a cpu request: the capture then shows a
// card backend and the boot aborts, so a cpu request that served from the card
// cannot happen silently. tools/tts_placement_check.sh runs both cases.
thread_local std::string* g_mtmd_capture = nullptr;

void route_mtmd_log(ggml_log_level level, const char* text, void*) {
    std::string s(text != nullptr ? text : "");
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (s.empty()) return;
    if (g_mtmd_capture != nullptr) g_mtmd_capture->append(s).append("\n");
    if (level == GGML_LOG_LEVEL_ERROR) log::error("mtmd", "%s", s.c_str());
    else if (level == GGML_LOG_LEVEL_WARN) log::warn("mtmd", "%s", s.c_str());
    else log::verbose("mtmd", "%s", s.c_str());
}
#endif

class LlamaTokenizer final : public Tokenizer {
public:
    explicit LlamaTokenizer(const llama_vocab* v) : v_(v) {}

    std::vector<int> encode(std::string_view text) override { return encode(text, false); }

    std::vector<int> encode(std::string_view text, bool add_special) override {
        // one llama_tokenize pass, an upper-bound buffer; the retry only when
        // the vocabulary reports more (src/exec/tokenize-once.h, audit 15).
        // add_special is llama-server's /tokenize flag: the BOS/EOS rule.
        return tokenize_once(
            [&](const char * p, int32_t len, int * out, int32_t cap) {
                return llama_tokenize(v_, p, len, reinterpret_cast<llama_token *>(out), cap,
                                      add_special, /*parse_special=*/true);
            },
            text, text.size() + 8);
    }

    std::string decode_one(int id) override {
        char buf[256];
        const int n = llama_token_to_piece(v_, id, buf, sizeof(buf), 0, /*special=*/true);
        if (n >= 0) return std::string(buf, static_cast<size_t>(n));
        std::string s(static_cast<size_t>(-n), '\0');
        llama_token_to_piece(v_, id, s.data(), -n, 0, true);
        return s;
    }

    // A tag string the vocabulary holds as ONE special token, as the ChatML
    // vocabularies do for their think markers. encode() with parse_special is
    // the shape test: it returns one token only when the whole string is that
    // token. The id rule adds the attribute test: tokenizing to one token is
    // not enough, because a vocabulary can fold a tag's text into a single
    // ORDINARY sub-word token, and deciding on that id would treat a
    // spelled-out mention as the real tag. So the token must also be a special
    // or control token (llama_vocab_get_attr; the Qwen think markers are
    // USER_DEFINED, so CONTROL alone would miss them). A vocabulary that
    // spells the tag as ordinary text returns several tokens or one non-special
    // one, and the caller keeps the text behaviour.
    std::vector<int> special_ids(std::string_view tag) override {
        const std::vector<int> t = encode(tag);
        if (t.size() != 1) return {};
        const enum llama_token_attr attr = llama_vocab_get_attr(v_, static_cast<llama_token>(t.front()));
        if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) return {};
        return t;
    }

    std::string decode(const std::vector<int>& ids) override {
        std::string out;
        for (int id : ids) out += decode_one(id);
        return out;
    }

    int eos_id() const override { return llama_vocab_eos(v_); }
    // LLAMA_TOKEN_NULL (-1) when the vocabulary has no BOS, which is the
    // "nothing to prepend" value the count path expects.
    int bos_id() const override { return llama_vocab_bos(v_); }

    int vocab_size() const override { return llama_vocab_n_tokens(v_); }

private:
    const llama_vocab* v_;
};

// ARCINT_SPEC_TOPK: verify logits top-k on the device (off until the card's CHECK arm passes; an
// explicit 0 keeps the full rows). ARCINT_SPEC_TOPK_CHECK: also read the full rows and compare the
// device candidate pairs against the host top-k, tolerance 0.
static bool spec_topk_on() {
    static const bool on = [] { const char * e = std::getenv("ARCINT_SPEC_TOPK"); return e != nullptr ? std::atoi(e) != 0 : false; }();
    return on;
}
static bool spec_topk_check() {
    static const bool on = [] { const char * e = std::getenv("ARCINT_SPEC_TOPK_CHECK"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}

// ARCINT_VERIFY_WALK_DEV: a greedy verify round's decision from the device (default-ON since TQ #516's
// B60 card row — it fires and is exact: 383 rounds answered on the card, 0 fell back, the CHECK arm's
// 0 differences at tolerance 0 and a byte-identical greedy capture; an explicit 0 keeps the full rows).
// One compact answer a round - the row ids, the
// accepted count, the bonus id, a needs-host flag - instead of the 1 + K rows. The reduction answers
// a round only when the decode is exactly that round's verify batch: a step combined with another
// lane's rows refuses (the draft is the round's own) and reads the rows, and the request's line says
// how many rounds fell back.
// ARCINT_VERIFY_WALK_DEV_CHECK: also read the full rows and compare the device's ids and decision
// against the host's, tolerance 0.
static bool verify_walk_dev_on() {
    static const bool on = [] { const char * e = std::getenv("ARCINT_VERIFY_WALK_DEV"); return e != nullptr ? std::atoi(e) != 0 : true; }();
    return on;
}
static bool verify_walk_dev_check() {
    static const bool on = [] { const char * e = std::getenv("ARCINT_VERIFY_WALK_DEV_CHECK"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}

class LlamaBackend final : public Backend {
    // A context checkpoint (--llama-checkpoints): what a lane holds after
    // n_tokens tokens
    struct Checkpoint {
        size_t n_tokens = 0;
        uint64_t req    = 0;   // the prefill that made it
        Bytes    state;        // the memory's PARTIAL_ONLY state (exec/bytes.h: allocated, not written)
        Bytes    dft_state;    // the drafter's (exec/spec_state.h): MTP's carried row, DFlash2's window
    };

public:
    LlamaBackend(const Config& cfg, int n_ctx) {
        // --device: one card, or the two cards of --llama-layer-split in layer
        // order. CPU names no card: llama/ggml run on the always-registered CPU
        // backend, and every card step below is skipped.
        const std::vector<std::string> wanted = cfg.llama_devices.empty() ? std::vector<std::string>{ cfg.device } : cfg.llama_devices;
        // one OpenCL platform may hold several cards: the pick is by device
        // (exec/opencl_card_select.h), and GGML_OPENCL_DEVICES names exactly
        // those devices for ggml's OpenCL backend (0023), one card or two. The
        // same step holds the start refusal: more than one GPU visible and no
        // card chosen (no --device, no ZE_AFFINITY_MASK). Without a choice the
        // model loads on GPU.0 alone and spills off the card into system memory
        // the operator cannot see; the start is refused here, before any pick
        // or load. GGML_OPENCL_DEVICES is not read: the loader below overwrites
        // it with this build's own pick. A CPU start is a choice: nothing is
        // enumerated, no card is checked.
        const auto env_set = [](const char* name) {
            const char* v = getenv(name);
            return v != nullptr && v[0] != 0;
        };
#ifdef ARCINT_LLAMA_SYCL
        const SyclDeviceSelection sel = sycl_select_device(
            wanted, sycl_enumerate, cfg.device_given,
            env_set("ZE_AFFINITY_MASK"), env_set("ONEAPI_DEVICE_SELECTOR"));
        if (!sel.error.empty()) throw std::runtime_error(sel.error);
        const std::vector<SyclDeviceDesc>& cards = sel.cards;
        const bool split = cards.size() > 1;
        if (split && cfg.llama_layer_split <= 0)
            throw std::runtime_error("two cards need --llama-layer-split K");
        std::string card_names;
        for (const SyclDeviceDesc& c : cards) card_names += (card_names.empty() ? "" : " + ") + c.name;
        const std::string dev_ids = oneapi_device_selector_value(cards);
        if (!sel.cpu) {
            const char* old_sel = getenv("ONEAPI_DEVICE_SELECTOR");
            if (old_sel != nullptr && old_sel[0] != 0 && dev_ids != old_sel)
                log::warn("load", "--device %s: ONEAPI_DEVICE_SELECTOR=%s in the environment, using %s",
                          cfg.device.c_str(), old_sel, dev_ids.c_str());
            setenv("ONEAPI_DEVICE_SELECTOR", dev_ids.c_str(), 1);
            // Enable immediate command lists for lower launch latency on Level Zero.
            if (!env_set("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"))
                setenv("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS", "1", 0);
            // Unified Runtime Level-Zero V2 calls urEnqueueKernelLaunchWithArgsExp
            // (zeCommandListAppendLaunchKernelWithArguments), which fails with error 44
            // (UR_RESULT_ERROR_UNSUPPORTED_FEATURE) on Debian trixie's libze1 1.20.6
            // (measured-here 2026-12-27 on B60 8086:e211). Default to the L0 V1 adapter
            // unless the operator explicitly sets SYCL_UR_USE_LEVEL_ZERO_V2.
            if (!env_set("SYCL_UR_USE_LEVEL_ZERO_V2"))
                setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "0", 0);
        } else if (const char* old_sel = getenv("ONEAPI_DEVICE_SELECTOR"); old_sel != nullptr && old_sel[0] != 0) {
            log::warn("load", "--device CPU: ONEAPI_DEVICE_SELECTOR=%s in the environment, unset (a CPU start names no device)",
                      old_sel);
            unsetenv("ONEAPI_DEVICE_SELECTOR");
        }
#else
        const DeviceSelection sel = select_device(wanted, opencl_enumerate, cfg.device_given,
                                                  env_set("ZE_AFFINITY_MASK"));
        if (!sel.error.empty()) throw std::runtime_error(sel.error);
        const std::vector<ClDeviceDesc>& cards = sel.cards;
        const bool split = cards.size() > 1;
        if (split && cfg.llama_layer_split <= 0)
            throw std::runtime_error("two cards need --llama-layer-split K");
        std::string card_names;
        for (const ClDeviceDesc& c : cards) card_names += (card_names.empty() ? "" : " + ") + c.name;
        const std::string dev_ids = ggml_opencl_devices_value(cards);
        // GGML_OPENCL_DEVICES wins over the platform/device pair (0023); a value
        // already in the environment that names other devices is replaced, named
        // once, because leaving it would place the model on the operator's cards.
        // A CPU start names no device: an inherited value is UNSET here, not
        // left for ggml's OpenCL backend to read, so the start is what its flags
        // say -- the empty device list below keeps every tensor on the CPU and
        // nothing in the environment can put one back on a card.
        if (!sel.cpu) {
            const char* old_devices = getenv("GGML_OPENCL_DEVICES");
            if (old_devices != nullptr && old_devices[0] != 0 && dev_ids != old_devices)
                log::warn("load", "--device %s: GGML_OPENCL_DEVICES=%s in the environment, using %s", cfg.device.c_str(),
                          old_devices, dev_ids.c_str());
            setenv("GGML_OPENCL_DEVICES", dev_ids.c_str(), 1);
            unsetenv("GGML_OPENCL_PLATFORM");
            unsetenv("GGML_OPENCL_DEVICE");
        } else if (const char* old_devices = getenv("GGML_OPENCL_DEVICES"); old_devices != nullptr && old_devices[0] != 0) {
            log::warn("load", "--device CPU: GGML_OPENCL_DEVICES=%s in the environment, unset (a CPU start names no device)",
                      old_devices);
            unsetenv("GGML_OPENCL_DEVICES");
        }
#endif
        llama_log_set(route_llama_log, nullptr);
        llama_backend_init();

        // KV streaming (I5): does the selected device take a paged FLASH_ATTN_EXT? The
        // probe is the node the cache will build (0119's API, 0122's kernel), asked
        // through the device's supports_op before any model loads; a flag it cannot
        // honour is refused, never run on the CPU reference. A CPU start has no card
        // to ask: the probe is not run, and the rule refuses the flag (the pages are
        // never streamed to the CPU).
        if (cfg.llama_kv_resident_mib > 0 || cfg.llama_kv_resident_decode_mib > 0) {
            const arcint::KvStreamAsk ask{ cfg.llama_kv_resident_mib, cfg.llama_kv_resident_decode_mib,
                                   sel.cpu ? false : kv_stream_probe(/*n_head_kv*/ 4, /*n_head*/ 24, /*rows*/ 6),
                                   !sel.cpu && cards[0].name.find("B60") != std::string::npos,
                                   /*flash attention*/ true, /* --llama-kv */ llama_kv_dtype(cfg) };
            const std::string no = arcint::kv_stream_refusal(ask);
            if (!no.empty()) throw std::runtime_error(no);
            kv_stream_paged_ = ask.has_paged_fa;
        }

        // --llama-expert-route-trace: set before the model's load, which reads
        // it once at the expert cache's init. Empty unsets, so an inherited
        // variable cannot turn the trace on behind the operator's back.
        if (cfg.llama_expert_route_trace.empty()) {
            unsetenv("LLAMA_EXPERT_ROUTE_TRACE");
        } else {
            setenv("LLAMA_EXPERT_ROUTE_TRACE", cfg.llama_expert_route_trace.c_str(), 1);
        }
        // --llama-expert-cache-save: the same rule, read at the cache's teardown
        if (cfg.llama_expert_cache_save.empty()) {
            unsetenv("LLAMA_EXPERT_CACHE_SAVE");
        } else {
            setenv("LLAMA_EXPERT_CACHE_SAVE", cfg.llama_expert_cache_save.c_str(), 1);
        }
        // the save's rule (the default xe is unset: the cache's own default)
        if (cfg.llama_expert_cache_save_rule.empty() || cfg.llama_expert_cache_save_rule == "xe") {
            unsetenv("LLAMA_EXPERT_CACHE_SAVE_RULE");
        } else {
            setenv("LLAMA_EXPERT_CACHE_SAVE_RULE", cfg.llama_expert_cache_save_rule.c_str(), 1);
        }

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers       = 999;
        // the GGUF's MTP layer, for --llama-mtp (unless --llama-mtp-gguf brings it)
        mp.load_mtp           = cfg.llama_mtp > 0 && cfg.llama_mtp_gguf.empty();
        int n_layer_gguf      = 0;
        // the GPU devices ggml lists are the cards GGML_OPENCL_DEVICES
        // selected, in its order (the build's one GPU backend is OpenCL); one
        // card and two alike. A build without 0023 lists one, and a platform
        // holding two cards registered both would list both -- a count that is
        // not the pick refuses the start, before a layer can land on the other
        // card. A CPU start lists no GPU device at all: the CPU is the path.
        if (!sel.cpu) {
            std::vector<ggml_backend_dev_t> found_gpus;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) found_gpus.push_back(d);
            }
#ifdef ARCINT_LLAMA_SYCL
            if (found_gpus.size() != cards.size())
                throw std::runtime_error(log::format("--device %s: llama.cpp lists %zu SYCL GPU devices for ONEAPI_DEVICE_SELECTOR=%s, not %zu",
                                                     cfg.device.c_str(), found_gpus.size(), dev_ids.c_str(),
                                                     cards.size()));
            // Match and order devs_ to match cards[i] (ONEAPI_DEVICE_SELECTOR may list devices in hardware order).
            std::vector<bool> used(found_gpus.size(), false);
            for (size_t i = 0; i < cards.size(); ++i) {
                bool matched = false;
                for (size_t j = 0; j < found_gpus.size(); ++j) {
                    if (!used[j] && cards[i].name == ggml_backend_dev_description(found_gpus[j])) {
                        devs_.push_back(found_gpus[j]);
                        used[j] = true;
                        matched = true;
                        break;
                    }
                }
                if (!matched)
                    throw std::runtime_error(log::format("--device %s: llama.cpp SYCL devices do not match picked %s",
                                                         cfg.device.c_str(), cards[i].name.c_str()));
            }
#else
            devs_ = std::move(found_gpus);
            if (devs_.size() != cards.size())
                throw std::runtime_error(log::format("--device %s: llama.cpp lists %zu GPU devices for GGML_OPENCL_DEVICES=%s, not %zu "
                                                     "(contrib/llama.cpp patch 0023)", cfg.device.c_str(), devs_.size(), dev_ids.c_str(),
                                                     cards.size()));
            // ggml's description is the device's CL_DEVICE_NAME, the name the pick read: a
            // different name is a different card (e.g. a llama.cpp without 0023, which
            // ignores GGML_OPENCL_DEVICES and registers platform 0's device), and the
            // start is refused rather than run on a card the log does not name
            for (size_t i = 0; i < cards.size(); ++i)
                if (cards[i].name != ggml_backend_dev_description(devs_[i]))
                    throw std::runtime_error(log::format("--device %s: llama.cpp's device %zu is %s (%s), not the picked %s",
                                                         cfg.device.c_str(), i, ggml_backend_dev_name(devs_[i]),
                                                         ggml_backend_dev_description(devs_[i]), cards[i].name.c_str()));
#endif
        }
        // the list is always null-terminated, and a CPU start's is empty: llama.cpp
        // then places no layer on a device (every tensor host memory, the CPU backend
        // runs it), and `mp.devices` says so rather than leaving the choice to libllama
        devs_.push_back(nullptr);
        if (sel.cpu) {
            // The proof, in the load log rather than in the flag: whatever ggml
            // registered for its card backend, none of it is in this model's
            // device list, so no layer lands on a device.
            size_t n_registered = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
                if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) ++n_registered;
            log::info("load", "--device CPU: %zu GPU device%s registered, none in the model's device list (no layer on a device)",
                      n_registered, n_registered == 1 ? "" : "s");
        }
        if (!split) {
            // exactly the picked device, so libllama cannot place a layer on
            // another one of the platform (mp.devices, null-terminated)
            mp.devices = devs_.data();
        }
        if (split) {
            // --llama-layer-split K: layers [0, K) on the first card, the rest
            // and the output on the second, exactly (exec/llama_layer_split.h)
            int nextn    = 0;
            n_layer_gguf = gguf_block_count(cfg.gguf_path, &nextn);
            if (n_layer_gguf < 0)
                throw std::runtime_error(log::format("--llama-layer-split: no <arch>.block_count in %s", cfg.gguf_path.c_str()));
            // the placement counts every block (llama.cpp's n_layer_all), but
            // an MTP block not loaded from this file (--llama-mtp-gguf, or no
            // --llama-mtp) runs nothing: K must leave the second card a block
            // that does
            const int n_run = mp.load_mtp ? n_layer_gguf : n_layer_gguf - nextn;
            if (!llama_layer_split_valid(n_run, cfg.llama_layer_split))
                throw std::runtime_error(log::format("--llama-layer-split %d: %s runs %d layers; K from 1 to %d puts layers on both cards",
                                                     cfg.llama_layer_split, cfg.gguf_path.c_str(), n_run, n_run - 1));
            const auto fr = llama_layer_split_fractions(n_layer_gguf, cfg.llama_layer_split);
            tensor_split_.assign(std::max<size_t>(llama_max_devices(), 2), 0.0f);
            tensor_split_[0] = fr[0];
            tensor_split_[1] = fr[1];
            mp.devices       = devs_.data();
            mp.split_mode    = LLAMA_SPLIT_MODE_LAYER;
            mp.tensor_split  = tensor_split_.data();
        }
        // --llama-expert-cache: slots on the card for the experts --llama-cpu-moe
        // keeps in host memory (contrib/llama.cpp patch 0021); under the layer
        // split a cache per card for its own layers (0024)
        const bool ec_on = cfg.llama_expert_cache_on();
#ifdef ARCINT_LLAMA_EXPERT_CACHE
        expert_profile_          = cfg.llama_expert_profile;
        mp.expert_cache_bytes    = static_cast<size_t>(cfg.llama_expert_cache_mib) << 20;
#ifdef ARCINT_LLAMA_SLOT_LOAN
        // 0 when the flag is off is an explicit off: LLAMA_SLOT_LOAN_MIB cannot
        // turn the loan on behind it (slot_loan::lend_param, finding 8)
        mp.slot_loan_bytes       = slot_loan::lend_param(cfg.llama_slot_loan_mib);
#endif
        mp.expert_cache_profile  = expert_profile_.empty() ? nullptr : expert_profile_.c_str();
        if (split && ec_on) {
#ifdef ARCINT_LLAMA_EXPERT_CACHE_DEV
            for (int mib : cfg.llama_expert_cache_mib_dev) expert_cache_bytes_dev_.push_back(static_cast<size_t>(mib) << 20);
            mp.expert_cache_bytes          = 0;
            mp.expert_cache_bytes_dev      = expert_cache_bytes_dev_.data();
            mp.n_expert_cache_bytes_dev    = expert_cache_bytes_dev_.size();
#else
            throw std::runtime_error("--llama-expert-cache on two cards: this build's llama.cpp lacks contrib/llama.cpp patch 0024");
#endif
        }
        // the experts are computed on the card (slots) and read by it from the
        // bank: the CPU's repacked copies would only cost host memory
        if (ec_on) mp.use_extra_bufts = false;
#else
        if (ec_on)
            throw std::runtime_error("--llama-expert-cache: this build's llama.cpp lacks contrib/llama.cpp patch 0021");
#endif
        // --llama-cpu-moe: the first N layers' experts in host memory, as
        // llama.cpp's --n-cpu-moe (common/common.h llm_add_n_cpu_ffn_overrides).
        // They are memory-mapped from the GGUF: the OpenCL device declares no
        // mmap support, and the default load mode would read the whole model
        // into anonymous memory (OOM for Flash-Next's 84 GiB).
        for (int i = 0; i < cfg.llama_cpu_moe; ++i)
            cpu_moe_patterns_.push_back(log::format("blk\\.%d\\.ffn_(up|down|gate|gate_up)_(ch|)exps", i));
        for (const std::string& pat : cpu_moe_patterns_)
            buft_overrides_.push_back({ pat.c_str(), ggml_backend_cpu_buffer_type() });
        if (!buft_overrides_.empty()) {
            buft_overrides_.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = buft_overrides_.data();
            mp.load_mode             = LLAMA_LOAD_MODE_MMAP;
            // The tensors an arch reads row by row on the host (Flash-Next's
            // 27 GiB n-gram table) as llama.cpp means them: MADV_RANDOM and
            // each graph's rows prefetched together. AUTO resolves to OFF for
            // a device without mmap support (llama-model.cpp:1525-1533), the
            // OpenCL one among them; the table was then an ordinary mapped
            // weight, each row a synchronous fault with the file's readahead
            // around it. The shard holding it also loses MAP_POPULATE
            // (llama-mmap.cpp:493): its other weights are faulted on demand
            mp.lazy_mode             = LLAMA_LAZY_MODE_ON;
        }
        // Dory (a looped nGPT, core/dory.h): refuse the options it cannot run with from the GGUF's
        // architecture, before the load, and hand libllama the loop count and the recurrent KV
        // mode the operator named as metadata overrides. Neither flag: the file's own values serve,
        // read back and reported below.
        const DoryOptions dory_opt{ cfg.llama_dory_loops, cfg.llama_dory_kv, cfg.llama_dory_max_loops };
        {
            const std::string arch_pre = gguf_architecture(cfg.gguf_path);
            if (const std::string no = dory_option_refusal(arch_pre, cfg.llama_mtp > 0 || !cfg.llama_mtp_gguf.empty(),
                                                           cfg.llama_dflash_on(), cfg.llama_layer_split > 0, dory_opt,
                                                           cfg.tts || !cfg.mmproj_path.empty());
                !no.empty())
                throw std::runtime_error(no);
            if (dory_opt.max_loops > 0) {
                // contrib/llama.cpp 0118: libllama builds the tables for the maximum at the load and reads it
                // from the environment; the flag is refused where the library cannot take it, and the
                // tables' maximum is read back below (llama_model_dory_loops_max)
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
                setenv("LLAMA_DORY_MAX_LOOPS", std::to_string(dory_opt.max_loops).c_str(), 1);
#else
                throw std::runtime_error("--llama-dory-max-loops: this build's llama.cpp lacks contrib/llama.cpp patch 0118");
#endif
            }
            if (dory_arch(arch_pre) && dory_opt.any()) {
                auto put = [&](const char* key, llama_model_kv_override_type tag) {
                    llama_model_kv_override o{};
                    o.tag = tag;
                    std::snprintf(o.key, sizeof(o.key), "%s", key);
                    kv_overrides_.push_back(o);
                    return &kv_overrides_.back();
                };
                kv_overrides_.reserve(3);
                const std::string a_pre(arch_pre);
                if (dory_opt.loops > 0) put((a_pre + ".num_loops").c_str(), LLAMA_KV_OVERRIDE_TYPE_INT)->val_i64 = dory_opt.loops;
                if (!dory_opt.kv_mode.empty())
                    std::snprintf(put((a_pre + ".recurrent_kv_cache_mode").c_str(), LLAMA_KV_OVERRIDE_TYPE_STR)->val_str,
                                  sizeof(kv_overrides_.back().val_str), "%s", dory_opt.kv_mode.c_str());
                kv_overrides_.push_back(llama_model_kv_override{});   // the terminator: an empty key
                mp.kv_overrides = kv_overrides_.data();
            }
            // The looped 27B (contrib/llama.cpp 0414-0422) takes the opposite shape from dory here,
            // on purpose: --llama-qwen35-loop-passes is the count the CONTEXT runs, and the rows it
            // runs on are reserved at the load by the engine's own LLAMA_QWEN35_LOOP_PASSES, which
            // arcint does NOT overwrite from a flag. Setting it would make a served count silently
            // shrink the reserve, and every later count above it would have no rows to run on. What
            // the load installed is read back below and refused against there (core/qwen35_loop.h).
        }
        const auto t_load     = clock_type::now();
        std::string model_buffer_lines;
        {
            // cleared on every way out of the load, a throw included: the pointer names a local
            struct CaptureScope {
                explicit CaptureScope(std::string* to) { g_model_buffer_capture = to; }
                ~CaptureScope() { g_model_buffer_capture = nullptr; }
                CaptureScope(const CaptureScope&)            = delete;
                CaptureScope& operator=(const CaptureScope&) = delete;
            } capture(&model_buffer_lines);
            model_ = llama_model_load_from_file(cfg.gguf_path.c_str(), mp);
        }
        if (model_ == nullptr)
            throw std::runtime_error(log::format("llama.cpp could not load %s", cfg.gguf_path.c_str()));
        // --llama-swa-window, three-state: a flag decides; with neither flag the model's own default does
        // (core/swa_window.h: on for Inkling 2 Mini, off for every other architecture)
        char swa_arch[64] = {};
        llama_model_meta_val_str(model_, "general.architecture", swa_arch, sizeof(swa_arch));
        swa_window_ = swa_window_effective(cfg.llama_swa_window_state, swa_arch);
        n_swa_      = llama_model_n_swa(model_);
        if (swa_window_ && n_swa_ > 0) {
            if (cfg.llama_swa_window_state < 0)
                log::info("load", "--llama-swa-window: the sliding-window layers keep %d cells + a ubatch (the Inkling default; --no-llama-swa-window turns it off)", n_swa_);
            else
                log::info("load", "--llama-swa-window: the sliding-window layers keep %d cells + a ubatch (set by --llama-swa-window)", n_swa_);
        } else if (swa_window_ && cfg.llama_swa_window_state > 0) {
            log::warn("load", "--llama-swa-window: this model has no sliding-window layers, the flag changes nothing");
        }
#ifdef ARCINT_LLAMA_EXPERT_CACHE
        if (ec_on) {
            llama_expert_cache_info ec{};
            if (!llama_model_expert_cache_info(model_, &ec))
                throw std::runtime_error("--llama-expert-cache: llama.cpp built no expert cache (no MoE layer in host memory?)");
#ifdef ARCINT_LLAMA_EXPERT_CACHE_DEV
            // one line per card's cache (the device names are llama.cpp's,
            // in --device order)
            const int n_ec = llama_model_expert_cache_count(model_);
            for (int i = 0; i < n_ec; ++i) {
                llama_expert_cache_info ei{};
                if (!llama_model_expert_cache_info_dev(model_, i, &ei)) continue;
                const char* dn = card_desc(llama_model_expert_cache_device(model_, i));
                log::info("load", "expert cache: %lld slots, %.2f GiB on the card %s, the other experts of its layers %.2f GiB in host memory",
                          static_cast<long long>(ei.slots), static_cast<double>(ei.bytes) / (1u << 30), dn ? dn : "?",
                          static_cast<double>(ei.bank_bytes) / (1u << 30));
                status_.mem_host_banks += ei.bank_bytes;
            }
            if (split) {
                // a card given a budget that built no cache (no MoE layer of
                // its range in host memory, or no memory) would run its
                // experts from host buffers: refused, as one card is
                int want = 0;
                for (int mib : cfg.llama_expert_cache_mib_dev) want += mib > 0;
                if (n_ec != want)
                    throw std::runtime_error(log::format("--llama-expert-cache: %d of the %d cards given a budget built a cache (llama.cpp's log says why)", n_ec, want));
            }
            ec_prev_dev_.assign(static_cast<size_t>(n_ec), llama_expert_cache_info{});
#else
            log::info("load", "expert cache: %lld slots, %.2f GiB on the card, the other experts %.2f GiB in host memory",
                      static_cast<long long>(ec.slots), static_cast<double>(ec.bytes) / (1u << 30),
                      static_cast<double>(ec.bank_bytes) / (1u << 30));
            status_.mem_host_banks = ec.bank_bytes;
#endif
        }

#ifdef ARCINT_LLAMA_SLOT_LOAN
        // the prefill-slot-loan: what the cache set up at load, not what was
        // asked for (a non-lendable tail or a smaller budget shortens it)
        llama_slot_loan_info sl{};
        if (cfg.llama_slot_loan_mib > 0 && llama_model_slot_loan_info(model_, &sl) && sl.bytes > 0) {
            loan_rule_.enabled    = true;
            loan_rule_.lend_bytes = sl.bytes;
            log::info("load", "slot loan: %d tail layers, %lld expert slots, %.2f GiB lendable in host memory",
                      sl.layers, static_cast<long long>(sl.slots), static_cast<double>(sl.bytes) / (1u << 30));
        } else if (cfg.llama_slot_loan_mib > 0) {
            log::warn("load", "--llama-slot-loan: the cache set up no lendable tail (its log says why); off");
        }
#endif
#endif

        // The models this engine serves, by the GGUF's own architecture (there
        // is no allowlist, DESIGN §3.1).
        // 'llama' is admitted at one geometry only, the Mistral Small 24B
        // family's: served for creative writing with Mistral Small 3.2's
        // finetune Cydonia 24B (operator, 2026-10-04). Others of the family
        // load too; their tool calls are not parsed (Qwen formats only,
        // src/core/toolcall.h). Their think blocks are split: the angle-bracket
        // tags (Cydonia) and the square-bracket tags (Magistral), see
        // ModelStatus::dialect. Gemma 4 E4B and Granite 4.2 8B are admitted the same way
        // (architecture and geometry, core/admission.cpp); Granite speaks the Qwen forms
        // (its template was read: the plain think pair, the function/parameter call form),
        // Gemma 4 its own (ChatDialect::Gemma4)
        char arch[64] = {};
        llama_model_meta_val_str(model_, "general.architecture", arch, sizeof(arch));
        const std::string a(arch);
        vocab_     = llama_model_get_vocab(model_);
        // The architecture and the geometry go to core/admission.cpp, a pure
        // function that is unit-tested with no model. The geometry's key length
        // is the architecture's own metadata key (absent: 0).
        ModelGeometry geometry;
        // a looped model's llama_model_n_layer is the executed count (112 at 2 loops, 192 at 4), and for
        // the looped 27B it is the cache-slot space the reserve sizes (176 at 8 passes of a 16-block
        // core): admission matches the physical blocks, the file's block_count (contrib/llama.cpp 0108)
#ifdef ARCINT_LLAMA_DORY
        geometry.n_layer = (a == "dory" || dory2_arch(a) || a == "inkling2_loop" || a == "qwen35_loop" || a == "nanbeige")
                               ? llama_model_n_layer_physical(model_)
                               : llama_model_n_layer(model_);
#else
        geometry.n_layer   = llama_model_n_layer(model_);
#endif
        geometry.n_embd    = llama_model_n_embd(model_);
        geometry.n_head    = llama_model_n_head(model_);
        geometry.n_head_kv = llama_model_n_head_kv(model_);
        if (geometry.n_head_kv == 0) {
            // Hybrid models whose layer 0 is non-attention (e.g. Dory 2.0 GDP 'M') report
            // n_head_kv(0) == 0; read attention.head_count_kv from GGUF metadata as for head_dim.
            char hkv[16] = {};
            if (llama_model_meta_val_str(model_, (a + ".attention.head_count_kv").c_str(), hkv, sizeof(hkv)) >= 0) {
                geometry.n_head_kv = std::atoi(hkv);
            }
        }
        geometry.n_vocab   = llama_vocab_n_tokens(vocab_);
        {
            char head_dim[16] = {};
            llama_model_meta_val_str(model_, (a + ".attention.key_length").c_str(), head_dim, sizeof(head_dim));
            geometry.head_dim = std::atoi(head_dim);
        }
        {
            // The FV51 flag (contrib/llama.cpp 0616): what tells a Neutrino-2 file from an
            // Inkling 2 Mini file with the same physical geometry (core/admission.cpp).
            // libllama renders a boolean as "true"/"false"; absent reads false.
            char fv51[8] = {};
            llama_model_meta_val_str(model_, (a + ".fv51").c_str(), fv51, sizeof(fv51));
            geometry.fv51 = std::string(fv51) == "true";
        }
        // --tts admits the audio-generation backbone's own architecture (Qwen3-TTS;
        // docs/milestone-1.2.0.md D4): its gen half needs --mmproj, checked after
        // this, and its text path is not served (the asset is not a language model).
        const Admission admitted = admit_model(a, geometry, cfg.tts);
        tier_           = admitted.tier;
        admitted_model_ = admitted.model;
        if (const std::string no = tts_backbone_refusal(a, cfg.tts); !no.empty())
            throw std::runtime_error(no);
        // the hard refusal is gone (operator 2026-11-23): anything libllama loads that the
        // spill guard passes is "runs". The tier's own refusals below are the only ones.
        // 'llama' at a second geometry: Llama 2 7B, the model of the community
        // llama-bench GPU tables (operator, 2026-11-04), so that arcint can stand in
        // one of their rows (tools/llama_scoreboard.py). A base model: no chat
        // template, so it takes the ChatML fallback below and is meant for the
        // token-id /v1/completions route.
        llama2_7b_ = admitted.model == AdmittedModel::Llama2_7B;
        dialect_   = dialect_of(admitted.model);
#ifdef ARCINT_LLAMA_DORY
        if (admitted.model == AdmittedModel::Dory1_0_4B || admitted.model == AdmittedModel::Dory2_0_4B) {
            const bool d2 = admitted.model == AdmittedModel::Dory2_0_4B;
            // the effective loop count and KV mode: the flag, else the file's value read back from
            // the loaded model's metadata (an override is not shown there), else libllama's default
            auto meta_str = [&](const std::string& key) {
                char buf[512] = {};
                return llama_model_meta_val_str(model_, key.c_str(), buf, sizeof(buf)) >= 0 ? std::string(buf) : std::string();
            };
            auto meta_int = [&](const std::string& key) { return std::atoi(meta_str(key).c_str()); };
            DoryGguf dg;
            dg.arch        = d2 ? "dory2" : "dory";
            dg.n_input     = meta_int(a + ".input_layer_count");
            dg.n_recurrent = meta_int(a + ".recurrent_layer_count");
            dg.n_output    = meta_int(a + ".output_layer_count");
            dg.loops       = meta_int(a + ".num_loops");
            dg.max_loops   = d2 ? meta_int(a + ".loop_conditioning.max_loops") : 0;
            dg.kv_mode     = meta_str(a + ".recurrent_kv_cache_mode");
            dg.pattern     = meta_str(a + ".layer_pattern");
            DoryServed ds;
            if (const std::string no = dory_resolve(dg, dory_opt, ds); !no.empty()) throw std::runtime_error(no);
            // the layers libllama built must be the ones the loop count implies: a loop count that
            // did not take effect is a refusal, never a quiet fallback to the file's
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
            // with the flag on the tables are those of N loops; with it off they are the unit's, and an
            // inherited LLAMA_DORY_MAX_LOOPS that built larger ones is named here, before the layer count
            // check reports it as a loop count that did not take effect
            if (const std::string no = dory_check_max(ds.max_loops, ds.loops, llama_model_dory_loops_max(model_)); !no.empty())
                throw std::runtime_error(no);
#endif
            if (const std::string no = dory_check_loaded(ds, llama_model_n_layer(model_), llama_model_n_layer_physical(model_));
                !no.empty())
                throw std::runtime_error(no);
            status_.dory_present = true;
            status_.dory         = ds;
            if (const std::string no = dory_loop_draft_arch_refusal(
                    ds.arch, cfg.llama_dory_loop_draft, ds.loops, ds.max_loops, cfg.llama_dory_loop_draft_loops);
                !no.empty())
                throw std::runtime_error(no);
            // --llama-swa-window with last_loop: the mode overwrites each loop
            // pass's KV, so a prompt's prefill depends on where the chunk
            // boundaries fall (upstream's own test compares such a model only
            // against the same batch; the probe measures 0.0268 nats mean KL on
            // the same prompt in another ubatch split). A checkpoint resume puts
            // the continuation on other boundaries, so the window cache cannot be
            // held to the probe's equivalence there: refused, per_loop serves.
            if (!d2 && swa_window_dory_refused(cfg.llama_swa_window_state, ds.kv_mode == "last_loop"))
                throw std::runtime_error("--llama-swa-window with a last_loop Dory KV: that mode's prefill is chunk-boundary "
                                         "dependent by design, so a checkpoint resume cannot be held to the same logits; "
                                         "serve --llama-dory-kv per_loop or start without --llama-swa-window");
        }
#else
        if (admitted.model == AdmittedModel::Dory1_0_4B || admitted.model == AdmittedModel::Dory2_0_4B)
            throw std::runtime_error("a dory model: this build's llama.cpp lacks contrib/llama.cpp patch 0108");
#endif
        // Nanbeige 4.3 3B (arch 'nanbeige', the pin's looped trunk, contrib/llama.cpp 0618): the
        // layers libllama built must be the ones the file's loop count implies - the KV cache
        // carries block_count * num_loops slots (44 for the shipped file's 22 blocks at 2 loops)
        // and the weights the block_count physical blocks - or the start is refused, never served
        // unlooped at half the KV (the same rule as Dory's, core/nanbeige.h). The spill guard's
        // context term reads the breakdown libllama allocated for exactly those slots; the numbers
        // go to the load log and /props.
#ifdef ARCINT_LLAMA_DORY
        if (a == "nanbeige") {
            auto nb_meta_str = [&](const std::string& key) {
                char buf[64] = {};
                return llama_model_meta_val_str(model_, key.c_str(), buf, sizeof(buf)) >= 0 ? std::string(buf) : std::string();
            };
            const int blocks = std::atoi(nb_meta_str(a + ".block_count").c_str());
            // 0 when the key is absent: the engine's own default is one pass (the bare file)
            const int loops  = std::atoi(nb_meta_str(a + ".num_loops").c_str());
            if (const std::string no = nanbeige_check_loaded(blocks, loops,
                                                             llama_model_n_layer(model_), llama_model_n_layer_physical(model_));
                !no.empty())
                throw std::runtime_error(no);
            status_.nanbeige_present     = true;
            status_.nanbeige_loops       = loops < 1 ? 1 : loops;
            status_.nanbeige_block_count = blocks;
            status_.nanbeige_kv_layers   = nanbeige_kv_layers(blocks, loops);
            status_.nanbeige_skip_norm   = nb_meta_str(a + ".skip_loop_final_norm") == "true";
            log::info("load", "nanbeige: %d physical blocks x %d loops = %d KV layers (skip_loop_final_norm=%s)",
                      blocks, status_.nanbeige_loops, status_.nanbeige_kv_layers,
                      status_.nanbeige_skip_norm ? "true" : "false");
        }
#else
        if (a == "nanbeige")
            throw std::runtime_error("a nanbeige model: this build's llama.cpp lacks contrib/llama.cpp patch 0108 "
                                     "(llama_model_n_layer_physical); the looped trunk's KV sizing cannot be checked without it");
#endif
        if (cfg.llama_dory_loop_draft > 0 && !status_.dory_present)
            throw std::runtime_error(dory_loop_draft_arch_refusal(a, cfg.llama_dory_loop_draft, 0, 0,
                                                                   cfg.llama_dory_loop_draft_loops));
        // Neutrino-2 (arch 'inkling2_loop' with fv51=true, TQ #460): the layers libllama built must
        // be the ones the file's loop geometry implies - the KV cache carries one slot per execution
        // layer (48 for the bundled file: 24 blocks, core [6, 18) at 3 passes, the pin's expansion,
        // contrib/llama.cpp 0137) and the weights the block_count physical blocks - or the start is
        // refused, never served unlooped at the wrong KV (the same rule as Nanbeige's,
        // core/neutrino2.h). The file's sliding-window pattern splits those execution layers into
        // windowed and full (40 + 8 for the bundled file); an unread pattern leaves the split at
        // zero and the check above does not depend on it. The numbers go to the load log and /props.
#ifdef ARCINT_LLAMA_DORY
        if (admitted.model == AdmittedModel::Neutrino2) {
            auto n2_meta_str = [&](const std::string& key) {
                char buf[512] = {};
                return llama_model_meta_val_str(model_, key.c_str(), buf, sizeof(buf)) >= 0 ? std::string(buf) : std::string();
            };
            const int blocks = std::atoi(n2_meta_str(a + ".block_count").c_str());
            // 0 when a key is absent: the engine's own default is one pass (the bare file)
            const int lstart = std::atoi(n2_meta_str(a + ".loop.start").c_str());
            const int lend   = std::atoi(n2_meta_str(a + ".loop.end").c_str());
            const int passes = std::atoi(n2_meta_str(a + ".loop.count").c_str());
            if (const std::string no = neutrino2_check_loaded(blocks, lstart, lend, passes,
                                                              llama_model_n_layer(model_), llama_model_n_layer_physical(model_));
                !no.empty())
                throw std::runtime_error(no);
            const auto split = neutrino2_attention_split(
                neutrino2_parse_swa_pattern(n2_meta_str(a + ".attention.sliding_window_pattern")), lstart, lend, passes);
            status_.neutrino2_present      = true;
            status_.neutrino2_block_count  = blocks;
            status_.neutrino2_loop_start   = lstart;
            status_.neutrino2_loop_end     = lend;
            status_.neutrino2_loop_passes  = passes < 1 ? 1 : passes;
            status_.neutrino2_kv_layers    = neutrino2_kv_layers(blocks, lstart, lend, passes);
            status_.neutrino2_swa_layers   = split.swa;
            status_.neutrino2_full_layers  = split.full;
            status_.neutrino2_swa_window   = n_swa_;
            status_.neutrino2_think_budget = kNeutrino2ThinkBudgetDefault;
            log::info("load", "neutrino2: %d physical blocks, loop core [%d, %d) x %d passes = %d KV layers "
                              "(fv51; %d windowed + %d full, window %d)",
                      blocks, lstart, lend, status_.neutrino2_loop_passes, status_.neutrino2_kv_layers,
                      split.swa, split.full, n_swa_);
        }
#else
        if (admitted.model == AdmittedModel::Neutrino2)
            throw std::runtime_error("a neutrino2 model: this build's llama.cpp lacks contrib/llama.cpp patch 0137 "
                                     "(llama_model_n_layer_physical); the looped core's KV sizing cannot be checked without it");
#endif
        // GDN rollback by replay is a list of arches. The qwen looped arches are on it: a pass is a
        // cache slot of its trunk block and its state is that slot's base row, which is the row the
        // replay gather reads. A looped arch that is not on the list would keep the snapshot planes and
        // say nothing, so the served loop would roll back by another mechanism than a qwen35 lane does.
        // Refused, not reverted quietly. Placed before the pass count so a refusal names the replay,
        // not the loop.
        if (arch_is_looped(a)) {
            const char* gdn_replay = std::getenv("LLAMA_GDN_REPLAY");
            if (const std::string no = qwen35_loop_replay_refusal(a, gdn_replay ? gdn_replay : ""); !no.empty())
                throw std::runtime_error(no);
        }
        // The looped 27B: what the file allows, what the load reserved and what the context runs,
        // read back from the engine (contrib/llama.cpp 0415) rather than believed from the flag, so
        // that a looped file cannot be served as an unlooped one by accident.
#ifdef ARCINT_LLAMA_LOOP_PASSES
        if (a == "qwen35_loop") {
            loop_.present  = true;
            loop_.max      = static_cast<int>(llama_model_loop_passes_max(model_));
            loop_.reserved = static_cast<int>(llama_model_loop_passes_reserved(model_));
            loop_.file     = static_cast<int>(llama_model_loop_passes_default(model_));
            // the rows a pass costs are the core's blocks, and the file states the core (the engine
            // sizes its slot space the same way: n_slot = n_phys + (reserved - 1) * (end - start))
            auto loop_meta = [&](const std::string& key) {
                char buf[64] = {};
                return llama_model_meta_val_str(model_, key.c_str(), buf, sizeof(buf)) >= 0 ? std::atoi(buf) : 0;
            };
            loop_.core = loop_meta(a + ".loop.end") - loop_meta(a + ".loop.start");
            loop_passes_ask_ = cfg.llama_qwen35_loop_passes;
            if (const std::string no = qwen35_loop_refusal(loop_passes_ask_, loop_, spec_ != nullptr); !no.empty())
                throw std::runtime_error(no);
            status_.loop_present         = loop_.present;
            // the slot space the reserve pays for: llama_model_n_layer carries it for this arch, and
            // it is the number an operator needs to know the switch's cost (64 + 7 x 16 = 176 rows
            // per sequence for the shipped file at its default reserve of 8)
            status_.loop_state_rows = static_cast<int>(llama_model_n_layer(model_));
            status_.loop_passes_max      = loop_.max;
            status_.loop_passes_reserved = loop_.reserved;
            status_.loop_passes_file     = loop_.file;
            log::info("load", "qwen35_loop: the file allows %d passes (it was trained at %d), the load reserved rows for %d, the context runs %d%s",
                      loop_.max, loop_.file, loop_.reserved, loop_passes_ask_ > 0 ? loop_passes_ask_ : qwen35_loop_implicit_passes(),
                      loop_passes_ask_ > 0 ? "" : " (no --llama-qwen35-loop-passes: one pass is the unlooped model)");
        }
#else
        if (a == "qwen35_loop" && cfg.llama_qwen35_loop_passes > 0)
            throw std::runtime_error("--llama-qwen35-loop-passes: this build's llama.cpp lacks contrib/llama.cpp patch 0414");
#endif
        // The "runs" tier parses no tool calls, so --tool-grammar would constrain a syntax no
        // caller reads: refused at start.
        if (!runs_may_use_tool_grammar(tier_) && cfg.tool_grammar)
            throw std::runtime_error("--tool-grammar: the 'runs' tier parses no tool calls (the template's call form "
                                     "is not known); start without --tool-grammar");
        // Gemma 4 speaks its own reasoning channel and tool-call form. --tool-grammar
        // constrains the Qwen call form (and Inkling's, below), so on this model it
        // would constrain the output to a syntax the model does not use: refused at
        // start. Inkling 2 Mini has its own call grammar (core/toolgrammar.h
        // generate_inkling_tool_grammar, after mainline's common/parsers/inkling.cpp).
        if ((dialect_.gemma4() || dialect_.muse_glimmer()) && cfg.tool_grammar)
            throw std::runtime_error("--tool-grammar constrains the Qwen tool-call form; this model calls tools in its "
                                     "own form (parsed into tool_calls without it): start without --tool-grammar");
        tokenizer_ = std::make_unique<LlamaTokenizer>(vocab_);
        n_vocab_   = static_cast<size_t>(llama_vocab_n_tokens(vocab_));
        // loop-guard door: the multi-newline ids, scanned ONCE here where the
        // vocabulary becomes known, so no request-time lazy scan exists and no
        // two lanes can race on a cache. A pure helper; the per-request path
        // only reads the result.
        loop_door_ids_ = scan_loop_guard_door_ids(*tokenizer_);
        log::info("loop-guard", "door: %zu multi-newline token(s) in a vocabulary of %d",
                  loop_door_ids_.size(), static_cast<int>(n_vocab_));
        // clean-turns: which ids end a turn for this vocabulary. The mask needs
        // the set, not just eos: a ChatML vocabulary ends a turn with its
        // end-of-turn id, and is_stop() asks llama_vocab_is_eog(), which answers
        // for both. Reading them from the vocabulary is why this file never
        // writes a control token out.
        eog_ids_.clear();
        for (llama_token t = 0; t < llama_vocab_n_tokens(vocab_); ++t)
            if (llama_vocab_is_eog(vocab_, t)) eog_ids_.push_back(t);

        // clean-turns: the think tags' ids, once at load. A tag the vocabulary
        // holds as one special token is decided by that id; a tag it spells as
        // text stays -1 and keeps the text behaviour.
        think_ids_qwen_  = build_think_ids(ChatDialect::Qwen);
        think_ids_ext_   = build_think_ids(ChatDialect::Extended);
        think_ids_gemma_ = build_think_ids(ChatDialect::Gemma4);
        think_ids_inkling_ = build_think_ids(ChatDialect::Inkling);
        // Harmony's own pair: the analysis opener is three tokens in this vocabulary, so it
        // stays -1 and the header is read as text, while the closer is one special token and
        // decides every channel block by its id (the closer is not EOG here: the turn survives
        // its analysis block).
        think_ids_harmony_ = build_think_ids(ChatDialect::Harmony);
        think_ids_muse_glimmer_ = build_think_ids(ChatDialect::MuseGlimmer);
        think_ids_neutral_ = build_think_ids(ChatDialect::Neutral);
        // One line, at load: what the id rule found, and where the text
        // fallback is in force. A served artifact whose tags the vocabulary
        // spells as text is then recognisable in the log, not only by its
        // behaviour.
        {
            const int oid = think_ids_qwen_.open_close_ids.empty()
                                ? -1
                                : think_ids_qwen_.open_close_ids.front().first;
            const int cid = think_ids_qwen_.open_close_ids.empty()
                                ? -1
                                : think_ids_qwen_.open_close_ids.front().second;
            log::debug("think",
                       "think-block ids: opener id %d (%s); closer id %d (%s)",
                       oid, oid >= 0 ? "one special token, decided by id" : "none, the text fallback is in force",
                       cid, cid >= 0 ? "one special token, decided by id" : "none, the text fallback is in force");
        }

        // Named lanes (--served-model-name A,B --lane-ctx CA,CB; DESIGN 4.2,
        // docs/campaigns/lanes-agent-subagent.md): a cap per lane, one KV
        // pool of their sum that every lane's cells live in (llama.cpp's
        // kv_unified, its server's --kv-unified; a sequence can use the whole
        // pool, llama-context.cpp:293-294, so the caps below are what keeps
        // each lane in its share). Equal lanes (--parallel N alone) keep a
        // stream of n_ctx each, as before.
        named_      = cfg.named_lanes();
        lanes_      = named_ ? static_cast<int>(cfg.lane_ctx.size()) : std::max(1, cfg.parallel);
        const int n_ctx_train = llama_model_n_ctx_train(model_);
        int64_t   pool        = 0;
        if (named_) {
            for (size_t i = 0; i < cfg.lane_ctx.size(); ++i) {
                if (n_ctx_train > 0 && cfg.lane_ctx[i] > n_ctx_train)
                    throw std::runtime_error(log::format("--lane-ctx %d (lane '%s'): %s was trained for %d", cfg.lane_ctx[i],
                                                         cfg.lane_names[i].c_str(), cfg.gguf_path.c_str(), n_ctx_train));
                pool += cfg.lane_ctx[i];
            }
            cap_   = cfg.lane_ctx;
            n_ctx_ = cap_[0];   // the first lane's: what an unnamed request gets
        } else {
            n_ctx_ = n_ctx > 0 ? n_ctx : std::min(n_ctx_train, 32768);
            cap_.assign(static_cast<size_t>(lanes_), n_ctx_);
            pool   = static_cast<int64_t>(n_ctx_) * lanes_;
        }
        n_batch_    = cfg.prefill_chunk > 0 ? cfg.prefill_chunk : 2048;
#ifndef ARCINT_LLAMA_SWA_WINDOW
        if (swa_window_)
            throw std::runtime_error("--llama-swa-window: this build's llama.cpp lacks contrib/llama.cpp patch 0153 "
                                     "(llama_memory_attn_seq_pos_min)");
#endif
        const bool dory_loop_draft_on = cfg.llama_dory_loop_draft > 0;
        llama_context_params cp = llama_context_default_params();
        // Self-speculative loop drafting forks a scratch sequence (seq_dft = lanes_)
        // inside a unified KV pool (zero-copy seq_cp) with +256 scratch cell headroom.
        cp.n_ctx           = static_cast<uint32_t>(dory_loop_draft_on ? pool + 256 : pool);
        cp.n_seq_max       = static_cast<uint32_t>(dory_loop_draft_seq_max(lanes_, dory_loop_draft_on));
        cp.kv_unified      = named_ || dory_loop_draft_on;
        cp.n_batch         = static_cast<uint32_t>(n_batch_);
        // with the expert cache a prefill ubatch gathers the bank's routed experts
        // over the link once: the whole batch in one ubatch reads them once per
        // n_batch tokens instead of per 512. --embedding asks the same: a
        // mean- or cls-pooled row is written per micro-batch, so an input longer
        // than the micro-batch would answer with its last chunk's pool alone --
        // the micro-batch is the whole batch there, and an input that still does
        // not fit is refused by name (embed(), docs/embedding-service.md).
        const bool whole_ubatch = ec_on || cfg.embedding;
        cp.n_ubatch        = static_cast<uint32_t>(whole_ubatch ? n_batch_ : std::min(n_batch_, 512));
        // --prefill-ubatch: the operator's micro-batch, capped at the chunk
        if (cfg.prefill_ubatch > 0) cp.n_ubatch = static_cast<uint32_t>(std::min(n_batch_, cfg.prefill_ubatch));
        cp.n_kv_reserve    = cfg.llama_reserve_cells;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        // 0121: the KV stream's resident budget, bytes; 0 = the whole cache in VRAM
        cp.kv_resident_size = cfg.llama_kv_resident_mib > 0 ? (uint32_t) cfg.llama_kv_resident_mib * 1024u * 1024u : 0;
        cp.type_k          = kv_type(cfg.llama_kv_k);
        cp.type_v          = kv_type(cfg.llama_kv_v);
        // --llama-swa-window: the library default (true) gives the SWA layers the
        // whole context, so a prefix trim is exact; false - the flag, or the model's
        // default - sizes them to n_swa + n_ubatch, and the saves below carry that window
        // in a checkpoint
        cp.swa_full        = !swa_window_;
        // CPU threads: the CPU-side experts' decode is memory-bound, and the
        // physical cores beat the SMT threads (measured-here, Flash-Next on a
        // 8-core/16-thread host: 11.4 t/s at 8 threads, 9.0 at 16)
        const int threads  = cfg.llama_threads > 0 ? cfg.llama_threads
                                                    : std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 2);
        cp.n_threads       = threads;
        cp.n_threads_batch = threads;
        // --llama-mtp / --llama-dflash / --llama-copy-lookup: per-token snapshots of the recurrent
        // state, so a rejected draft rolls back on the device
        // (llama_memory_seq_rm); a verify of N + 1 rows rolls back up to N
        const int n_spec = std::max(std::max(cfg.llama_copy_lookup, cfg.llama_dory_loop_draft),
                                    cfg.llama_dflash_on() ? cfg.llama_dflash : std::max(cfg.llama_mtp, 0));
        if (n_spec > 0) cp.n_rs_seq = static_cast<uint32_t>(n_spec);
        // logits rows: the last token a step, or a verify's 1 + drafts, per
        // lane (as llama.cpp's speculative loop sets them). Unbounded,
        // llama.cpp reserves them for a whole ubatch, vocabulary-wide: the
        // coder with its MTP layer then no longer fit the A770 (engine
        // resets, measured-here)
        cp.n_outputs_max_per_seq = static_cast<uint32_t>(1 + n_spec);
        cp.n_outputs_max         = cp.n_outputs_max_per_seq * static_cast<uint32_t>(lanes_);
        // --tts (docs/milestone-1.2.0.md A4): the gen-audio pipeline feeds
        // embedding batches to the backbone and reads its hidden states
        // (llama_get_embeddings_ith), so the context needs embeddings=1. A
        // llama.cpp embedding context outputs EVERY token of a batch, which
        // the language path's logits reservation above cannot hold; lift it to
        // llama.cpp's n_batch default for that path, as tts.cpp runs it. Else
        // the helper's prompt decode fails: "pooled embedding requires that
        // all tokens are output".
        if (cfg.tts) {
            cp.embeddings            = true;
            cp.n_outputs_max         = 0;   // 0 = llama.cpp's n_batch
            cp.n_outputs_max_per_seq = 0;   // 0 = n_outputs_max
        }
        // --embedding (docs/embedding-service.md): both properties are the
        // context's and are set here, once, at the load: the pooling
        // (llama_context_params::pooling_type) and the embeddings output.
        // llama_set_embeddings() is not called on this context again -- it
        // marks the scheduler for a re-reserve whenever the value changes
        // (llama-context.cpp's set_embeddings), and a re-reserve inside a
        // request is the per-request reload a served request must not pay.
        //
        // What the permanent flag costs is the pooled modes' LM head: a
        // context that outputs embeddings with a pooling other than none skips
        // the LM head in every graph it builds (llama-graph.cpp's build_logits
        // drops t_logits), so such a unit answers the embedding routes only
        // and refuses the language ones by name (api/handlers.cpp). --pooling
        // none keeps the head, so that unit serves both routes.
        //
        // The output reservation is lifted as in the TTS arm above, because an
        // embedding batch outputs EVERY token of the batch (llama.cpp refuses
        // a pooled embedding otherwise: "pooled embedding requires that all
        // tokens are output").
        if (cfg.embedding) {
            cp.embeddings            = true;
            cp.pooling_type          = pooling_of(cfg.pooling);
            cp.n_outputs_max         = 0;   // 0 = llama.cpp's n_batch
            cp.n_outputs_max_per_seq = 0;   // 0 = n_outputs_max
        }
#ifdef ARCINT_LLAMA_SLOT_LOAN
        // the loan asks the context for the loan chunk; without a loan the buffers
        // stay reserved for the resident chunk (a 1,000-token follow-up pays
        // neither a reserve nor a refill)
        if (loan_rule_.enabled) {
            if (lanes_ > 1)
                throw std::runtime_error("--llama-slot-loan: one lane (a second lane must never see a lent slot)");
            loan_chunk_          = static_cast<uint32_t>(cfg.llama_loan_chunk > 0 ? cfg.llama_loan_chunk : n_batch_);
            cp.n_ubatch_reserve  = slot_loan::floor_chunk(loan_chunk_, loan_rule_);
        }
#endif
#ifdef ARCINT_LLAMA_DORY
        if (status_.dory_present) {
            // forecast the card memory before the allocation, term by term (core/dory.h), log it for every
            // start and warn when it passes the card's OpenCL figure. The weight term is what libllama
            // said it placed on the card; without such a line the whole file's tensor bytes stand in.
            // The cells are libllama's own (the pool and a lane's share padded to 256). The mask of the compute
            // term spans one sequence's cells: the pool under a unified cache or one lane, a lane's share
            // otherwise (libllama's n_ctx_seq), and --llama-reserve-cells caps it (the buffer stays at the
            // reserve and deeper batches take smaller micro-batches). dory_start_forecast composes all of it
            const std::uint64_t wcard = dory_card_weight_bytes(model_buffer_lines);
            const std::uint64_t wfig = wcard > 0 ? wcard : llama_model_size(model_);
            const std::uint64_t card_bytes = cards.empty() ? 0 : cards[0].mem_bytes;
            if (status_.dory.arch == "dory2") {
                const Dory2StartForecast st2 =
                    dory2_start_forecast(wfig, status_.dory.kv_layers, status_.dory.gdp_state_layers,
                                         static_cast<int>(cp.n_seq_max), cfg.llama_kv_k, cfg.llama_kv_v, pool, lanes_,
                                         cp.kv_unified, cfg.llama_reserve_cells, static_cast<int>(cp.n_ubatch));
                log::info("load", "%s",
                          dory2_forecast_line(st2.card, card_bytes, static_cast<int>(cp.n_ubatch), wcard > 0).c_str());
                if (const std::string w = dory2_fit_warning(st2.card, card_bytes, st2.cells, status_.dory.kv_layers,
                                                             status_.dory.gdp_state_layers,
                                                             static_cast<int>(cp.n_seq_max), cfg.llama_kv_k, cfg.llama_kv_v);
                    !w.empty())
                    log::warn("load", "%s", w.c_str());
            } else {
                const DoryStartForecast st =
                    dory_start_forecast(wfig, status_.dory.kv_layers, cfg.llama_kv_k,
                                        cfg.llama_kv_v, pool, lanes_, cp.kv_unified, cfg.llama_reserve_cells,
                                        static_cast<int>(cp.n_ubatch));
                log::info("load", "%s",
                          dory_forecast_line(st.card, card_bytes, static_cast<int>(cp.n_ubatch), wcard > 0).c_str());
                if (const std::string w = dory_fit_warning(st.card, card_bytes, st.cells, status_.dory.kv_layers,
                                                           cfg.llama_kv_k, cfg.llama_kv_v);
                    !w.empty())
                    log::warn("load", "%s", w.c_str());
            }
        }
#endif
        ctx_               = llama_init_from_model(model_, cp);
        if (ctx_ == nullptr) throw std::runtime_error("llama.cpp could not create a context");
#ifdef ARCINT_LLAMA_DORY
        if (status_.dory_present) {
            // what libllama built, counted: the KV cache layers of a throwaway 256-cell context (the
            // layer set does not depend on the size), by the cache tensors of a reserved graph. The
            // flag's echo is not the proof; this is
            llama_context_params tp = llama_context_default_params();
            tp.n_ctx           = 256;
            tp.n_batch         = 8;
            tp.n_ubatch        = 8;
            tp.n_seq_max       = 1;
            tp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            tp.type_k          = cp.type_k;
            tp.type_v          = cp.type_v;
            llama_context* tctx = llama_init_from_model(model_, tp);
            if (tctx == nullptr) throw std::runtime_error("dory: could not create the context that counts the KV cache layers");
            int built = 0;
            if (ggml_cgraph* gr = llama_graph_reserve(tctx, 8, 1, 8)) {
                for (int il = 0; il < status_.dory.table_layers; ++il) {
                    const std::string nm = "cache_k_l" + std::to_string(il);
                    if (ggml_graph_get_tensor(gr, nm.c_str()) != nullptr) ++built;
                }
            }
            llama_free(tctx);
            if (const std::string no = dory_check_kv(status_.dory, built); !no.empty()) throw std::runtime_error(no);
            log::info("load", "%s", status_.dory.arch == "dory2" ? dory2_boot_line(status_.dory).c_str()
                                                                   : dory_boot_line(status_.dory).c_str());
        }
#endif
        // llama.cpp pads the context to 256 (llama-context.cpp:291); the caps
        // are multiples of 256 (config.cpp), so a pool of any other size is a
        // context this engine did not ask for
        if (named_ && static_cast<int64_t>(llama_n_ctx(ctx_)) != pool)
            throw std::runtime_error(log::format("named lanes: llama.cpp made a KV pool of %u tokens, not the lanes' %lld",
                                                 llama_n_ctx(ctx_), static_cast<long long>(pool)));
        // a cell window per lane in the pool (contrib/llama.cpp 0026): lane i
        // finds its cells in its own range and attends over that range only.
        // Without it a lane's attention spans the pool up to its highest used
        // cell, the other lane's included: the subagent decoded 14.2 t/s with
        // the agent lane 130k deep, 38.4 with the pool empty (measured-here,
        // docs/campaigns/lanes-agent-subagent.md)
        std::vector<uint32_t> windows;
        if (named_) {
            windows.assign(cap_.begin(), cap_.end());
            windows_ = llama_memory_seq_windows(llama_get_memory(ctx_), windows.data(), lanes_);
            if (!windows_)
                log::warn("load", "named lanes: this model's KV cache takes no cell windows; a lane's attention "
                                  "spans the pool's used cells");
        }
        if (cfg.llama_mtp > 0) {
            // --llama-mtp-gguf: the MTP block (with its own embeddings and LM
            // head) as a second model, as llama.cpp loads an MTP-only file
            // for draft-mtp (common/arg.cpp, speculative.draft.mparams);
            // every tensor on the card. Under the layer split, on
            // --llama-mtp-card (default the first): it reads only the last
            // layer's rows, through host memory, so any card can run it.
            // Strata keeps its drafter on the last stage
            // (generate.cpp:2498-2500); here the A770, the last card, drafted
            // in 1.95 s a request against the B60's 0.94 (measured-here). The
            // GGUF's own MTP layer is its last layer, on the last card
            llama_model* mtp_model = model_;
            if (!cfg.llama_mtp_gguf.empty()) {
                // a head file without output.weight (patch 0105) has no LM head for a context that asks for
                // logits: refused here, before the load, unless the draft vocabulary is set. Its rows are
                // then read from the served file (DraftHead), the MTP context returns rows only
                {
                    const MtpHeadFile hf = probe_mtp_head_file(cfg.llama_mtp_gguf);
                    const std::string why = mtp_head_file_refusal(hf, !cfg.llama_mtp_vocab.empty());
                    if (!why.empty()) throw std::runtime_error(log::format("--llama-mtp-gguf %s: %s", cfg.llama_mtp_gguf.c_str(), why.c_str()));
                    if (hf.arch == "qwen35moe" && !hf.has_output && !hf.has_shared_head)
                        log::info("mtp", "the head file has no output.weight: the draft rows come from %s", cfg.gguf_path.c_str());
                }
                llama_model_params dp = llama_model_default_params();
                dp.n_gpu_layers       = 999;
                dp.load_mtp           = true;
                if (split) {
                    mtp_devs_     = { devs_[static_cast<size_t>(std::max(0, cfg.llama_mtp_card))], nullptr };
                    dp.devices    = mtp_devs_.data();
                } else {
                    dp.devices    = devs_.data();   // the picked card, as the target model's
                }
                mtp_model_            = llama_model_load_from_file(cfg.llama_mtp_gguf.c_str(), dp);
                if (mtp_model_ == nullptr)
                    throw std::runtime_error(log::format("llama.cpp could not load %s", cfg.llama_mtp_gguf.c_str()));
                mtp_model = mtp_model_;
            }
            std::string err;
            spec_ = make_llama_mtp(mtp_model, ctx_, cfg.llama_mtp, lanes_, n_batch_, static_cast<int>(cp.n_ubatch),
                                   threads, cfg.llama_mtp_gguf.empty() ? cfg.gguf_path : cfg.llama_mtp_gguf,
                                   cfg.llama_mtp_vocab, cfg.llama_mtp_min_p, cfg.llama_mtp_policy,
                                   cfg.llama_mtp_cost_seed, cp.type_k, cp.type_v, cp.kv_unified, cp.n_kv_reserve,
                                   cfg.gguf_path, err);
            if (!spec_) throw std::runtime_error(log::format("--llama-mtp %d: %s", cfg.llama_mtp, err.c_str()));
            n_draft_ = cfg.llama_mtp;
            mtp_min_p_ = cfg.llama_mtp_min_p;   // the trace records it (exec/mtp_trace.h)
            mtp_depth_max_ = cfg.llama_mtp_depth_max;   // --llama-mtp-depth-max (exec/spec_depth.h)
            if (windows_ && !spec_->set_kv_windows(windows.data(), lanes_))
                log::warn("load", "named lanes: the MTP draft context takes no cell windows; its attention spans "
                                  "the pool's used cells");
        }
        if (cfg.llama_dflash_on()) {
            // --llama-dflash-gguf: the DFlash2 drafter as a second model,
            // every tensor on the card (llama.cpp's draft model,
            // common/speculative.cpp:2671-2689); the target's embeddings and
            // LM head are shared through ctx_other, not loaded twice.
            // config.cpp refuses it with --llama-mtp and under the layer split
            llama_model_params dp = llama_model_default_params();
            dp.n_gpu_layers       = 999;
            dp.devices            = devs_.data();   // the picked card (one card here: config.cpp refuses the split)
            dflash_model_         = llama_model_load_from_file(cfg.llama_dflash_gguf.c_str(), dp);
            if (dflash_model_ == nullptr)
                throw std::runtime_error(log::format("llama.cpp could not load %s", cfg.llama_dflash_gguf.c_str()));
            std::string err;
            int         n_dft = cfg.llama_dflash;   // the drafter's block may allow fewer
            // Neutrino-2 EAGLE-3 v2 (eagle3_v2), Inkling 2 DSpark (dflash.has_markov_context), or DFlash2
            eagle3_v2_ = llama_model_is_eagle3_v2(dflash_model_);
            dspark_    = !eagle3_v2_ && llama_model_is_dspark_markov(dflash_model_);
            if (!dspark_ && !eagle3_v2_ && (cfg.llama_dflash_kv_k != "f16" || cfg.llama_dflash_kv_v != "f16"))
                throw std::runtime_error(log::format("--llama-dflash-kv %s:%s: the DFlash2 drafter's context takes f16 only "
                                                     "(the flag is the DSpark / EAGLE-3 v2 drafter's)", cfg.llama_dflash_kv_k.c_str(),
                                                     cfg.llama_dflash_kv_v.c_str()));
            if (!dspark_ && !cfg.llama_dflash_shortlist_probe.empty())
                throw std::runtime_error("--llama-dflash-shortlist-probe: this drafter has no Markov chain "
                                         "(the flag is the DSpark drafter's)");
            // --llama-dflash-shortlist's value (dspark_shortlist_resolve): the flag's when given; absent, 512 for a
            // DSpark drafter and 0 (off) for a DFlash2 one — the drafter's kind is known only here. 512 on the card's
            // measurement against DSpark off: +27.9 % at 32k and +15.8 % at 77k (the K512 card leg, the B60 at 165 W, width 3), 52.68 against
            // K = 256's 51.26 t/s at depth 0 (the K sweep). K = 256 met 0241's gate (+16.9 / +21.4 / +13.6 % at
            // d0 / 32k / 77k). The reference's coding profile serves 256; arcint defaults to 512 on that measurement
            const int shortlist = dspark_shortlist_resolve(cfg.llama_dflash_shortlist_given, cfg.llama_dflash_shortlist, dspark_);
            if (!dspark_ && cfg.llama_dflash_shortlist_given && cfg.llama_dflash_shortlist > 0)
                throw std::runtime_error(log::format("--llama-dflash-shortlist %d: this drafter has no Markov chain "
                                                     "(the flag is the DSpark drafter's)", cfg.llama_dflash_shortlist));
            spec_   = eagle3_v2_ ? make_llama_eagle3_v2(dflash_model_, ctx_, n_dft, lanes_, cfg.llama_dflash_ubatch, threads,
                                                        cfg.llama_dflash_min_p, cp.kv_unified, cfg.llama_dflash_kv_k,
                                                        cfg.llama_dflash_kv_v, err)
                    : dspark_    ? make_llama_dspark(dflash_model_, ctx_, n_dft, lanes_, cfg.llama_dflash_ubatch, threads,
                                                     cfg.llama_dflash_min_p, cp.kv_unified, cfg.llama_dflash_kv_k,
                                                     cfg.llama_dflash_kv_v, shortlist, cfg.llama_dflash_shortlist_given,
                                                     cfg.llama_dflash_shortlist_probe, err)
                                 : make_llama_dflash(dflash_model_, ctx_, n_dft, lanes_, cfg.llama_dflash_ubatch, threads,
                                                     cfg.llama_dflash_min_p, cp.kv_unified, err);
            if (!spec_)
                throw std::runtime_error(log::format("--llama-dflash-gguf %s: %s", cfg.llama_dflash_gguf.c_str(), err.c_str()));
            n_draft_ = n_dft;
            dflash_  = true;
            mtp_min_p_ = cfg.llama_dflash_min_p;   // the trace's `minp` for this arm
            if (windows_ && !spec_->set_kv_windows(windows.data(), lanes_))
                log::warn("load", "named lanes: the DFlash draft context takes no cell windows (a sliding-window "
                                  "cache); its attention spans its own window");
        }
        if (dory_loop_draft_on) {
            std::string err;
            auto loops_fn = [this](int seq) -> int {
                if (dory_turn_ && seq >= 0 && static_cast<size_t>(seq) < slot_loops_.size())
                    return slot_loops_[static_cast<size_t>(seq)];
                return status_.dory.loops;
            };
            spec_ = make_llama_dory_loop_draft(ctx_, cfg.llama_dory_loop_draft, cfg.llama_dory_loop_draft_loops,
                                               lanes_, cfg.llama_dory_loop_draft_min_p, std::move(loops_fn), err);
            if (!spec_)
                throw std::runtime_error(log::format("--llama-dory-loop-draft %d: %s", cfg.llama_dory_loop_draft, err.c_str()));
            n_draft_                      = cfg.llama_dory_loop_draft;
            dory_loop_draft_              = true;
            mtp_min_p_                    = cfg.llama_dory_loop_draft_min_p;
            status_.dory_loop_draft       = n_draft_;
            status_.dory_loop_draft_loops = cfg.llama_dory_loop_draft_loops;
        }
        if (cfg.llama_copy_lookup > 0) {
            if (spec_) {
                spec_ = make_llama_copy_lookup_overlay(std::move(spec_), n_draft_, cfg.llama_copy_lookup, lanes_,
                                                       cfg.llama_copy_lookup_ngram, cfg.llama_copy_lookup_min);
                n_draft_ = std::max(n_draft_, cfg.llama_copy_lookup);
            } else {
                std::string err;
                spec_ = make_llama_copy_lookup(ctx_, cfg.llama_copy_lookup, lanes_, cfg.llama_copy_lookup_ngram,
                                               cfg.llama_copy_lookup_min, err);
                if (!spec_)
                    throw std::runtime_error(log::format("--llama-copy-lookup %d: %s", cfg.llama_copy_lookup, err.c_str()));
                n_draft_ = cfg.llama_copy_lookup;
            }
        }
        status_.mtp_enabled    = n_draft_ > 0 && !dflash_ && cfg.llama_mtp > 0;
        status_.dflash_enabled = dflash_;
        status_.dflash_drafts  = dflash_ ? n_draft_ : 0;
        status_.dflash_kind    = !dflash_ ? "" : eagle3_v2_ ? "eagle3_v2" : dspark_ ? "dspark" : "dflash2";
        slot_tokens_.resize(static_cast<size_t>(lanes_));
        // --llama-dory-max-loops: the count each lane's cells were written at, and the one the context
        // is set to. Every request is served at one count (generate), a decode sets it under mu_
        if (status_.dory_present && status_.dory.max_loops > 0) {
            if (spec_ && !dory_loop_draft_)
                throw std::runtime_error("--llama-dory-max-loops: a drafter shares the context's decodes; start without --llama-mtp/-dflash");
            dory_turn_       = true;
            dory_ctx_loops_  = status_.dory.loops;
            slot_loops_.assign(static_cast<size_t>(lanes_), status_.dory.loops);
        }
#ifdef ARCINT_LLAMA_LOOP_PASSES
        // The pass count once per context, before a lane exists: the dory frame sets its count per
        // lane between decodes, a request can move it, and a change clears that lane's memory. There
        // is no per-request lever here (nothing in the request says how many passes it wants) and the
        // geometry cannot say whether a lane's cached GDN states were written at another count, so
        // the count is the process's, set before the first decode. Read back, and a context that does
        // not run it is a refusal: the rule of a dory loop count that did not take effect.
        if (loop_passes_ask_ > 0 && loop_.present) {
            if (!llama_set_loop_passes(ctx_, static_cast<uint32_t>(loop_passes_ask_))) {
                if (const std::string no = qwen35_loop_refusal(loop_passes_ask_, loop_, spec_ != nullptr); !no.empty())
                    throw std::runtime_error(no);
                throw std::runtime_error("llama_set_loop_passes(" + std::to_string(loop_passes_ask_) +
                                         ") was refused for a count the file allows and the load reserved");
            }
            loop_.passes = static_cast<int>(llama_get_loop_passes(ctx_));
            if (loop_.passes != loop_passes_ask_)
                throw std::runtime_error("the context runs " + std::to_string(loop_.passes) + " passes, --llama-qwen35-loop-passes asked for " +
                                         std::to_string(loop_passes_ask_) + ": the count did not take effect");
            status_.loop_passes = loop_.passes;
            log::info("load", "qwen35_loop: the context runs %d passes of the %d the file allows (a count that changes clears the cache and re-prefills)",
                      loop_.passes, loop_.max);
        } else if (loop_.present) {
            loop_.passes      = static_cast<int>(llama_get_loop_passes(ctx_));
            status_.loop_passes = loop_.passes;
        }
#endif
        comb_decoding_.assign(static_cast<size_t>(lanes_), false);
        comb_stalled_.assign(static_cast<size_t>(lanes_), false);
        // context checkpoints only where llama.cpp makes them: a memory that
        // cannot remove a partial sequence (recurrent, or the recurrent part
        // of a hybrid, or the SWA window when it is window-sized). An
        // attention-only full-size cache trims, and its PARTIAL_ONLY state
        // would be the whole KV
        ckpt_max_  = cfg.llama_checkpoints;
        ckpt_step_ = static_cast<size_t>(std::max(cfg.llama_checkpoint_step, 1));
        const bool can_snapshot = llama_model_is_hybrid(model_) || llama_model_is_recurrent(model_) ||
                                  (swa_window_ && n_swa_ > 0);
        if (const std::string no = checkpoints_refusal(cfg.llama_checkpoints_asked, can_snapshot, a); !no.empty())
            throw std::runtime_error(no);
        ckpt_on_   = ckpt_max_ > 0 && can_snapshot;
        // a q8_0 / q4_0 K/V restore of sliding-window cells writes no bytes on a GPU
        // backend whose llama.cpp lacks the view write (OpenCL without 0209; SYCL if
        // either half of its check fails — core/swa_window.h); a binary built against a
        // llama.cpp tree without the view-write path keeps 1.8.1's refusal: no
        // checkpoints, and the prompt is re-read where it would have resumed. The llama
        // engine runs on the device it picked (devs_, the build's one GPU backend); the
        // SYCL backend carries the byte copy at tensor->data + offset and the folded view
        // offset that make the restore correct, checked at configure
        {
            const auto q4q8 = [](ggml_type t) { return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0; };
            ckpt_stale_ = swa_ckpt_restore_refused(n_swa_, !devs_.empty() && devs_[0] != nullptr,
                                                   q4q8(cp.type_k), q4q8(cp.type_v), kKvViewWrites);
            if (ckpt_stale_ && ckpt_on_) {
                ckpt_on_ = false;
                log::warn("load", "context checkpoints: off for this start. A sliding-window cache at %s K / %s V "
                                  "cannot be restored on %s by this build: its llama.cpp lacks the q8_0 / q4_0 "
                                  "view-write path (the cells' bytes would not be written back); a follow-up that "
                                  "changes earlier text re-reads the whole prompt. f16 K/V keeps checkpoints",
                          ggml_type_name(cp.type_k), ggml_type_name(cp.type_v), kBackendLabel);
            }
#if defined(ARCINT_ASSUME_KV_VIEW_WRITES) && !defined(ARCINT_LLAMA_KV_VIEW_WRITES)
            if (ckpt_on_ && n_swa_ > 0 && (q4q8(cp.type_k) || q4q8(cp.type_v)))
                log::warn("load", "RED-CASE BUILD (ARCINT_ASSUME_KV_VIEW_WRITES): q8_0 / q4_0 sliding-window "
                                  "checkpoints are restored although this llama.cpp lacks the view-write patch; "
                                  "a restore brings back positions and not bytes. Not for serving");
#endif
        }
        if (ckpt_max_ > 0 && !can_snapshot)
            log::info("load", "context checkpoints: none, a '%s' model has no recurrent memory; its attention cache trims", a.c_str());
        // the baseline the save's guard compares against: the partial state of an
        // empty lane. It holds the recurrent headers and no SWA cell, so a
        // checkpoint whose size does not exceed it carries no sliding-window state
        if (ckpt_on_ && swa_window_ && n_swa_ > 0)
            ckpt_empty_bytes_ = llama_state_seq_get_size_ext(ctx_, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        n_ubatch_  = static_cast<int>(cp.n_ubatch);
        ckpts_.resize(static_cast<size_t>(lanes_));

        const char* tmpl = llama_model_chat_template(model_, nullptr);
        template_source_ = "gguf";
        if (!cfg.chat_template_text.empty()) {
            // --chat-template-file: the file's text replaces the embedded one for
            // everything below (the render, the capabilities, the renderer
            // material and its hash). This is the only read of the embedded
            // template; parse_args already checked the file parses.
            tmpl             = cfg.chat_template_text.c_str();
            template_source_ = "file";
            log::info("load", "chat template: %zu bytes from --chat-template-file (the embedded one is not used)",
                      cfg.chat_template_text.size());
        } else if (tmpl == nullptr) {
            // A "runs" model without a template: no ChatML guess. The chat routes answer a 400
            // naming the cause; /v1/completions (token ids and text) serves. The template object
            // is still built from empty text so /props' capability read does not crash; no chat
            // request can reach it (handlers.cpp's has_chat_template gate).
            // The tier's question alone, not the dialect's: with NO template there is nothing
            // that could carry call framing, so the 400 path stands for every runs dialect.
            if (!cfg.tts && !llama2_7b_ && tier_ == AdmissionTier::Runs) {
                status_.has_chat_template = false;
                template_source_ = "none";
                log::warn("load", "%s carries no chat template: chat routes answer 400 ('%s'), /v1/completions "
                          "serves; no ChatML guess", cfg.gguf_path.c_str(),
                          runs_no_chat_template_refusal().c_str());
            } else {
                // --tts: the audio-generation backbone (Qwen3-TTS) ships no chat
                // template; its prompt is built by libmtmd's gen pipeline (text +
                // codec language), not from these messages. Fall back to ChatML so
                // a stray chat request renders rather than crashes — the speech
                // routes are the unit's own contract.
                // Llama 2 7B (the GPU tables' base model) ships none either; its route is
                // the token-id /v1/completions.
                if (!cfg.tts && !llama2_7b_)
                    throw std::runtime_error(log::format("%s carries no chat template", cfg.gguf_path.c_str()));
                log::warn("load", "%s carries no chat template: using the ChatML fallback for a stray chat request",
                          cfg.gguf_path.c_str());
                // static: tmpl points into it and is copied after this block ends
                static const std::string chatml_fallback =
                    "{% for message in messages %}" + std::string(markers::kTurnStart) +
                    "{{ message['role'] }}\n{{ message['content'] }}" + std::string(markers::kTurnEnd) +
                    "\n{% endfor %}{% if add_generation_prompt %}" + std::string(markers::kTurnStart) +
                    "assistant\n{% endif %}";
                tmpl = chatml_fallback.c_str();
                template_source_ = "chatml-fallback";
            }
        }
        // a "runs" model with no template has no text to carry: the empty source builds the
        // template object (so /props' capability read is safe), and no chat request reaches it
        template_src_ = chat_template_text(tmpl);
        status_.has_chat_template = template_source_ != "none";
        // A model without a BOS (or EOS) token reports LLAMA_TOKEN_NULL (-1), and
        // llama_vocab_get_text(-1) throws a range error (Inkling 2 Mini has no BOS):
        // the template then sees an empty string, as for a token without text.
        const llama_token bos_id = llama_vocab_bos(vocab_);
        const llama_token eos_id = llama_vocab_eos(vocab_);
        const char* bos = bos_id >= 0 ? llama_vocab_get_text(vocab_, bos_id) : nullptr;
        const char* eos = eos_id >= 0 ? llama_vocab_get_text(vocab_, eos_id) : nullptr;
        template_ = std::make_unique<minja::chat_template>(template_src_, bos ? bos : "", eos ? eos : "");
        // The template decides the dialect's chat form (core/chat.cpp
        // dialect_from_template): the admission table is the fallback for a model
        // it does not name yet, the served template wins where it is Inkling's.
        dialect_ = dialect_from_template(template_src_, dialect_);
        // W6 follow-up 2: the pre-flight, so /props is accurate from the first
        // second, not only after the first GET. The canonical hash and the
        // served body's dump admit valid UTF-8 only; a vocabulary or template
        // whose text is not will never build the material. One pass over the
        // vocabulary's text at load; Qwen vocabularies pass it.
        if (template_source_ == "none") {
            // Carried from the branch above: the unit serves no chat template at all, so no
            // dialect's framing is there to build from. Chat routes answer 400.
            material_failed_.store(true, std::memory_order_relaxed);
            log::warn("load", "renderer material will not be built: the unit carries no chat "
                              "template; token mode is off on this unit");
        } else if (!runs_builds_renderer(tier_, dialect_)) {
            // The "runs" tier builds no renderer material for a dialect whose call form the
            // parser cannot know from the template: its parser rows advertise the Qwen call
            // form, which an unknown model's output would not match. Token mode is off. A unit
            // that speaks Harmony is the exception -- the same decision, in one line, in
            // core/admission.cpp, and the start warning reads it from there.
            material_failed_.store(true, std::memory_order_relaxed);
            log::warn("load", "renderer material will not be built: the 'runs' tier parses no tool calls "
                              "with this dialect; token mode is off on this unit");
        } else if (dialect_.gemma4() || dialect_.inkling() || dialect_.muse_glimmer() || dialect_.dory2()) {
            // The gateway's renderer material carries the Qwen parser rows only
            // ("qwen3-coder/1"); advertising them for this model would be wrong.
            // Dory 2.0 has its bracketed kDory2ToolCalls/kDory2Args form on top of the
            // template's XML form, which a qwen3-coder gateway parser does not read.
            material_failed_.store(true, std::memory_order_relaxed);
            log::warn("load", "renderer material will not be built: the gateway parser knows the Qwen tool-call "
                              "form only, not this model's; token mode is off on this unit");
        } else if (!cfg.tts) {
            const int  n_text  = static_cast<int>(llama_vocab_n_tokens(vocab_));
            const bool text_ok = renderer_text_utf8_ok(n_text, [&](int id) {
                const char* t = llama_vocab_get_text(vocab_, id);
                return t == nullptr ? std::string_view() : std::string_view(t);
            }, template_src_);
            if (!text_ok) {
                material_failed_.store(true, std::memory_order_relaxed);
                log::warn("load", "renderer material will not be built: the vocabulary or the chat "
                                  "template is not valid UTF-8; token mode is off on this unit");
            }
        }
        if (ckpt_on_) {
            user_start_ = tokenizer_->encode(user_start_text());
            log::info("load", "context checkpoints: up to %d a lane, %zu tokens apart, user messages %s%s%s", ckpt_max_,
                      ckpt_step_, user_start_.empty() ? "not found in the template" : "found",
                      swa_window_ && n_swa_ > 0 ? ", carrying the sliding window (empty state " : "",
                      swa_window_ && n_swa_ > 0 ? log::format("%zu bytes)", ckpt_empty_bytes_).c_str() : "");
        }

        char desc[128] = {};
        llama_model_desc(model_, desc, sizeof(desc));
        const std::string file = std::filesystem::path(cfg.gguf_path).filename().string();
        status_.id          = file;
        status_.served_id   = cfg.served_model_name.empty() ? file : cfg.served_model_name;
        status_.loaded      = true;
        status_.n_ctx       = n_ctx_;
        status_.n_ctx_train = llama_model_n_ctx_train(model_);
        // a looped model reports the weights' blocks here and the executed layers under /props "dory";
        // the looped 27B's executed count is its slot space, so the same choice, and /props "qwen35_loop"
        // carries the reserve's rows
#ifdef ARCINT_LLAMA_DORY
        status_.n_layer =
            status_.dory_present ? status_.dory.physical_layers
                                 : ((status_.loop_present || status_.nanbeige_present) ? llama_model_n_layer_physical(model_)
                                                                                       : llama_model_n_layer(model_));
#else
        status_.n_layer     = status_.dory_present ? status_.dory.physical_layers : llama_model_n_layer(model_);
#endif
        status_.weights_bytes = llama_model_size(model_);
        status_.kv_precision  = llama_kv_dtype(cfg);
        status_.kv_stream.resident_mib = cfg.llama_kv_resident_mib;
        status_.kv_stream.decode_mib   = cfg.llama_kv_resident_decode_mib;
        status_.kv_stream.paged_fa     = kv_stream_paged_;
        status_.kv_stream.requested    = cfg.llama_kv_stream_on();
        status_.arch          = arch;
        // The embeddings surface's two published numbers: the width of a
        // served vector (the OUTPUT width, which is what a pooled row has and
        // what the OpenAI shape answers; it differs from the input width for
        // the models whose two differ) and the pooling the context runs, read
        // off the context so it is the artifact's metadata resolved through
        // --pooling, never the flag alone. The name is published only in the
        // mode that creates a pooled context; without --embedding this is a
        // language context and a pooling name would describe nothing served.
        status_.n_embd    = llama_model_n_embd_out(model_);
        status_.embedding = cfg.embedding;
        if (cfg.embedding) {
            status_.pooling = pooling_name(llama_pooling_type(ctx_));
            // the load line the smoke test reads the served pooling off, in the
            // same "pooling type = N" spelling libllama's own load prints
            log::info("load", "embeddings | n_embd %d | pooling type = %d (%s) | normalize %d",
                      status_.n_embd, static_cast<int>(llama_pooling_type(ctx_)),
                      status_.pooling.c_str(), cfg.embd_normalize);
        }
        {
            // llama_model_desc is "<arch> <size label> <file type>"; the file
            // type ("Q4_K - Medium", "IQ2_XS - 2.3125 bpw") is the quant
            const std::string d_s(desc);
            const size_t      a = d_s.find(' ');
            const size_t      b = a == std::string::npos ? a : d_s.find(' ', a + 1);
            status_.quant       = b == std::string::npos ? std::string() : d_s.substr(b + 1);
        }
        status_.dialect = dialect_;
        status_.admission_tier = admission_tier_name(tier_);
        status_.checkpoints    = checkpoints_status(ckpt_max_, can_snapshot, ckpt_stale_);
        SamplerDefaults d;
        d.temperature        = 0.7f;
        d.top_p              = 0.8f;
        d.top_k              = 20;
        d.repetition_penalty = 1.05f;
        d.presence_penalty   = 0.0f;
        d.provenance         = "provisional";
        if (auto err = sampler_defaults_apply_card(d, [&](const char* key) -> std::optional<std::string> {
                char val[64] = {};
                if (llama_model_meta_val_str(model_, key, val, sizeof(val)) < 0) return std::nullopt;
                return std::string(val);
            }))
            throw std::runtime_error(cfg.gguf_path + ": " + *err);
        if (auto err = apply_operator_defaults(cfg, d)) throw std::runtime_error(*err);
        log::info("load", "sampler defaults (%s): temp %.3g, top_p %.3g, top_k %d, repetition %.3g",
                  d.provenance.c_str(), d.temperature, d.top_p, d.top_k, d.repetition_penalty);
        status_.sampler_defaults = d;
#ifdef ARCINT_MTMD
        // --mmproj: the multimodal projector (libmtmd) side by side with the
        // backbone. Its own clip/gen graphs run on the same OpenCL backend
        // (mtmd_context_params_default use_gpu). With no audio-generation
        // model, the TTS branch later refuses (docs/milestone-1.2.0.md A4).
        if (!cfg.mmproj_path.empty()) {
            mtmd_context_params mtp = mtmd_context_params_default();
            // --tts-gen-device cpu: the audio-generation mmproj's own clip graphs
            // (speaker encoder, code predictor, code2wav) on the CPU, the
            // backbone (libllama) on the card -- the hybrid placement the
            // TTS real-time campaign measured as the best arm. One mmproj
            // context takes one backend for all its halves (clip.cpp); the TTS
            // mmproj carries no vision half. "gpu" is the default. A CPU start
            // places the projector on the CPU as well: no card was named, and
            // libmtmd's own choice would take one.
            const bool cpu_request = cfg.tts && cfg.tts_gen_device == "cpu";
            const char* force_env  = std::getenv("ARCINT_TTS_GEN_FORCE_GPU");
            const bool  forced_gpu = force_env != nullptr && std::strcmp(force_env, "1") == 0;
            mtp.use_gpu       = !((cpu_request || sel.cpu) && !forced_gpu);
            mtp.print_timings = cfg.verbosity >= 1;
            mtmd_log_set(route_mtmd_log, nullptr);
            std::string clip_log;
            g_mtmd_capture = &clip_log;
            mctx_ = mtmd_init_from_file(cfg.mmproj_path.c_str(), model_, mtp);
            g_mtmd_capture = nullptr;
            if (mctx_ == nullptr)
                throw std::runtime_error(log::format("libmtmd could not load %s", cfg.mmproj_path.c_str()));
            if (cpu_request) {
                // red if the mmproj graphs landed on the card: the clip_init
                // line names the device it built
                std::string on_card;
                for (size_t p = 0; (p = clip_log.find("CLIP using ", p)) != std::string::npos; ) {
                    const size_t e = clip_log.find("\n", p);
                    const std::string line = clip_log.substr(p, e == std::string::npos ? std::string::npos : e - p);
                    if (line.find("CLIP using CPU backend") == std::string::npos) on_card = line;
                    p += line.size();
                }
                if (!on_card.empty())
                    throw std::runtime_error(
                        log::format("--tts-gen-device cpu: libmtmd built an mmproj clip context on the card, not the CPU "
                                    "('%s'; the placement was not applied). ARCINT_TTS_GEN_FORCE_GPU=1 is the red switch that "
                                    "negates the request for the placement check",
                                    on_card.c_str()));
            }
            status_.mmproj_loaded = true;
            const mtmd_caps mcap = mtmd_get_cap_from_file(cfg.mmproj_path.c_str());
            status_.mmproj_vision = mcap.inp_vision;
            status_.mmproj_audio  = mcap.inp_audio;
            const mtmd_gen_audio_info gen = mtmd_gen_audio_get_info(mctx_);
            tts_info_ = gen;   // the gen half's type and sample rate, for --tts
            log::info("load", "mmproj: %s (image input%s; docs/milestone-1.2.0.md)", cfg.mmproj_path.c_str(),
                      gen.type != MTMD_GEN_AUDIO_TYPE_NONE ? " + audio generation" : "");
        }
#else
        if (!cfg.mmproj_path.empty())
            throw std::runtime_error("--mmproj: this build's llama.cpp lacks libmtmd (tools/mtmd)");
#endif
        // --tts: the enrolled voices' profiles (D5). One <dir>/<name>/ with a
        // profile.json (tools/tts_enrol.py) and reference.wav; enabled entries
        // only are exposed, as names, and their language rides along. The
        // reference path never leaves this process and no bytes leave the host.
        if (cfg.tts) {
            if (tts_info_.type == MTMD_GEN_AUDIO_TYPE_NONE)
                throw std::runtime_error("--tts: the mmproj carries no audio-generation half "
                                         "(mtmd_gen_audio_get_info().type == none; docs/milestone-1.2.0.md D4)");
            std::error_code ec;
            if (!std::filesystem::is_directory(cfg.tts_profiles, ec))
                throw std::runtime_error(log::format("--tts-profiles: %s is not a readable directory",
                                                     cfg.tts_profiles.c_str()));
            for (const std::filesystem::directory_entry& e : std::filesystem::directory_iterator(cfg.tts_profiles, ec)) {
                if (!e.is_directory()) continue;
                std::ifstream meta(e.path() / "profile.json");
                if (!meta) continue;   // not a profile directory
                json pr;
                try {
                    pr = json::parse(meta);
                } catch (const json::exception& ex) {
                    log::warn("load", "tts: %s/profile.json is not valid JSON (%s); skipped",
                              e.path().string().c_str(), ex.what());
                    continue;
                }
                TtsProfile p;
                p.name          = pr.value("name", e.path().filename().string());
                p.language      = pr.value("language", std::string());
                p.enabled       = pr.value("enabled", false);
                p.reference_wav = (e.path() / "reference.wav").string();
                if (!p.enabled) continue;   // the API serves the enabled ones only
                if (!std::filesystem::exists(p.reference_wav)) {
                    log::warn("load", "tts: '%s' has no reference.wav; skipped", p.name.c_str());
                    continue;
                }
                tts_profiles_.emplace(p.name, std::move(p));
            }
            for (const auto& [name, prof] : tts_profiles_) {
                (void)prof;
                status_.voices.push_back(name);
            }
            std::sort(status_.voices.begin(), status_.voices.end());
            status_.tts = true;
            tts_lang_   = cfg.tts_lang;
            tts_gen_.resize(static_cast<size_t>(lanes_));
            log::info("load", "tts: %zu enrolled voice%s from %s, language %s, gen pipeline %s (%d Hz)",
                      status_.voices.size(), status_.voices.size() == 1 ? "" : "s",
                      cfg.tts_profiles.c_str(), tts_lang_.c_str(),
                      tts_info_.type == MTMD_GEN_AUDIO_TYPE_QWEN3TTS ? "qwen3tts"
                                                                     : static_cast<int>(tts_info_.type) == MTMD_GEN_AUDIO_TYPE_POCKETTTS ? "pockettts" : "none",
                      tts_info_.sample_rate);
            if (status_.voices.empty())
                log::warn("load", "tts: no enabled voice in %s: /v1/audio/speech refuses every voice until one "
                                  "is enrolled (tools/tts_enrol.py)", cfg.tts_profiles.c_str());
        }
        // The spill guard: what libllama placed on the card(s) and on the host, by
        // kind, from its own accounting; the card's total from the driver's xe region figure (OpenCL's
        // global size only as a logged fallback); and the start decision. This runs after every load-time
        // device allocation: the target context, a second MTP/DFlash model and its context, the draft head's
        // rows, the expert cache's slots/Q8_0 banks/gather mirror/loan tail, and the projector. Host-resident
        // bytes by design (a pinned expert bank, host buffers) are their own line and never a refusal
        // reason: only the device demand plus the request-growth margin and the other clients' share is
        // bounded. The allocations come out of the driver's region total, which is why that figure is the
        // budget. A part that is not known before the first request (the OpenCL scratch preallocations, the
        // bank-stream ring, the loan's request-time reserve) is in the margin, measured on a card; anything
        // the process holds on the card above the known demand is the fdinfo residual term below.
        // A CPU start has no card to bound: the block runs nothing, mem_cards stays empty and /props'
        // card block names no card.
        if (!cards.empty()) {
            std::vector<size_t> card_weights(cards.size(), 0), card_context(cards.size(), 0),
                                card_compute(cards.size(), 0), card_cache(cards.size(), 0),
                                card_draft(cards.size(), 0);
            std::vector<int> card_ec(cards.size(), -1);   // the cache index on each card
            auto card_of = [&](ggml_backend_dev_t dev) {
                for (size_t i = 0; i < cards.size(); ++i)
                    if (devs_[i] == dev) return i;
                return size_t{0};   // a buffer the pick cannot name: card 0's worst case
            };
            for (const auto& [buft, d] : llama_get_memory_breakdown(ctx_)) {
                if (buft == nullptr) continue;
                if (ggml_backend_buft_is_host(buft)) { status_.mem_host += d.total(); continue; }
                const size_t ci = card_of(ggml_backend_buft_get_device(buft));
                card_weights[ci] += d.model;
                card_context[ci] += d.context;
                card_compute[ci] += d.compute;
                status_.mem_device_weights += d.model;
                status_.mem_device_context += d.context;
                status_.mem_device_compute += d.compute;
            }
            // the drafter is a second context and, when --llama-mtp-gguf/-dflash names a file, a
            // second model; the MTP head rows are its own buffer. An MTP context built on the target
            // model (no head file) reports the target's weights again, so only its context and compute
            // terms are new here; the model's weights stay the target's line above.
            const bool draft_shares_model = !cfg.llama_mtp_gguf.empty() ? false : (cfg.llama_mtp > 0 && !cfg.llama_dflash_on());
            size_t head_ci = cards.empty() ? 0 : cards.size() - 1;
            const llama_context* dctx = spec_ ? spec_->draft_context() : nullptr;
            if (dctx != nullptr) {
                for (const auto& [buft, d] : llama_get_memory_breakdown(dctx)) {
                    if (buft == nullptr) continue;
                    if (ggml_backend_buft_is_host(buft)) {
                        // a draft context on the target model would repeat the target's host buffers
                        if (!draft_shares_model) status_.mem_host += d.total();
                        continue;
                    }
                    const size_t ci = card_of(ggml_backend_buft_get_device(buft));
                    head_ci         = ci;
                    // an MTP context built on the target model reports the target's weights again:
                    // only its own context and compute are new; a separate head model adds its weights
                    const size_t n = d.context + d.compute + (draft_shares_model ? 0 : d.model);
                    card_draft[ci] += n;
                    status_.mem_draft_device += n;
                }
                if (spec_) {
                    const size_t hb = spec_->draft_head_device_bytes();
                    card_draft[head_ci] += hb;
                    status_.mem_draft_device += hb;
                }
            }
            // the expert cache's own on-card figure: its slots, the Q8_0 banks, the gather mirror and the
            // loan's tail buffer. It is allocated by llama-expert-cache.cpp outside the breakdown.
#ifdef ARCINT_LLAMA_EXPERT_CACHE
            {
                const int n_ec = llama_model_expert_cache_count(model_);
                for (int k = 0; k < n_ec; ++k) {
                    llama_expert_cache_info ei{};
                    if (!llama_model_expert_cache_info_dev(model_, k, &ei)) continue;
                    size_t ci = 0;
                    const char* dn = llama_model_expert_cache_device(model_, k);
                    if (dn != nullptr)
                        for (size_t i = 0; i < cards.size(); ++i)
                            if (ggml_backend_dev_name(devs_[i]) == std::string(dn)) ci = i;
                    card_cache[ci] += ei.bytes;
                    card_ec[ci] = k;
                    status_.mem_cache_device += ei.bytes;
                }
            }
#endif
            bool worst_allowed = false;
            int worst_rank = 0;   // 0 fits, 1 allowed-spill, 2 refused
            size_t worst_card = 0;
            // the budget the operator accepts (0: off), and the host figure that must cover it:
            // a spill is xe's shmem, outside this process's RSS and cgroup, so only the host's
            // MemAvailable bounds it (0 when /proc/meminfo cannot be read: the guard refuses).
            const size_t spill_budget = spill_budget_bytes(cfg.llama_allow_spill_gib);
            const size_t host_available = host_mem_available_bytes("/proc/meminfo");
            std::vector<size_t> card_totals(cards.size(), 0);
            std::vector<llama_card_memory_data> card_cms(cards.size());
            std::vector<SpillDecision> card_decs;
            std::vector<CardMemoryStatus> card_cards;
            for (size_t i = 0; i < cards.size(); ++i) {
                llama_card_memory_data cm{};
                const bool driver = llama_device_card_memory(devs_[i], &cm) && cm.driver;
                const size_t total = driver ? cm.total : static_cast<size_t>(cards[i].mem_bytes);
                if (!driver)
                    log::warn("load", "spill guard: the driver's card figure is not available on %s (%s); using OpenCL's "
                              "%.0f MiB, which is not the figure allocations come out of",
                              cards[i].name.c_str(), cm.why[0] ? cm.why : "no reason", total / (1024.0 * 1024.0));
                const size_t other = (cm.used_known && cm.process_vram0 > 0 && cm.used > cm.process_vram0)
                                         ? cm.used - cm.process_vram0 : 0;
                if (driver && !cm.used_known)
                    log::warn("load", "spill guard: the driver's used is not a figure on %s (%s); the other clients' share "
                              "stays 0 and the total still bounds the start", cards[i].name.c_str(), cm.why);
                SpillFacts f;
                f.weights          = card_weights[i];
                f.context          = card_context[i];
                f.compute          = card_compute[i];
                f.cache_device     = card_cache[i];
                f.cache_flag_mib   = i < cfg.llama_expert_cache_mib_dev.size()
                                         ? static_cast<size_t>(cfg.llama_expert_cache_mib_dev[i])
                                         : static_cast<size_t>(cfg.llama_expert_cache_mib);
                if (card_ec[i] >= 0)
                    f.cache_project = [this, k = card_ec[i]](size_t flag_mib) {
                        return llama_model_expert_cache_projected_bytes(model_, k, cache_flag_bytes(flag_mib));
                    };
                f.draft_device     = card_draft[i];
                // informational only: the breakdown's host buffers and the cache's pinned banks are
                // disjoint (the cache's bbank/b_lendbank are allocated by llama-expert-cache.cpp, not
                // registered in the model's breakdown), and neither is a refusal term.
                f.host_by_design   = status_.mem_host + status_.mem_host_banks;
                f.card_total       = total;
                f.card_from_driver = driver;
                f.process_vram0    = cm.process_vram0;
                f.other_clients    = other;
                f.n_ctx            = n_ctx_;
                f.spill_budget     = spill_budget;
                f.host_available   = host_available;
                const SpillDecision dec = spill_guard(f);
                card_totals[i] = total;
                card_cms[i]    = cm;
                card_decs.push_back(dec);
                CardMemoryStatus cs;
                cs.total = total;
                cs.weights = card_weights[i];
                cs.context = card_context[i];
                cs.compute = card_compute[i];
                cs.cache = card_cache[i];
                cs.draft = card_draft[i];
                cs.other = other;
                cs.unlisted = dec.unlisted;
                cs.driver = driver;
                cs.fits = dec.fits;
                cs.fit_n_ctx = dec.fit_n_ctx;
                cs.fit_cache = dec.fit_cache;
                cs.fit_cache_flag_mib = dec.fit_cache_flag_mib;
                cs.verdict = dec.fits ? "fits" : (dec.refuse ? "refused" : "allowed-spill");
                card_cards.push_back(cs);
                const int rank = dec.refuse ? 2 : (dec.fits ? 0 : 1);
                if (rank > worst_rank) { worst_rank = rank; worst_card = i; }
                if (i == 0) {
                    status_.mem_card             = total;
                    status_.mem_card_from_driver = driver;
                    status_.mem_used_known       = cm.used_known;
                    status_.mem_driver_used      = cm.used;
                    status_.mem_process_vram0    = cm.process_vram0;
                    status_.mem_other_clients    = other;
                    status_.mem_unlisted         = dec.unlisted;
                    status_.mem_growth_margin    = f.margin;
                    status_.mem_spill_fits       = dec.fits;
                    status_.mem_spill_refused    = dec.refuse;
                    status_.mem_fit_n_ctx        = dec.fit_n_ctx;
                    status_.mem_fit_cache        = dec.fit_cache;
                    status_.mem_fit_cache_flag_mib = dec.fit_cache_flag_mib;
                    status_.mem_spill_verdict    = dec.fits ? "fits" : (dec.refuse ? "refused" : "allowed-spill");
                }
                if (!dec.fits) {
                    if (dec.refuse) {
                        log::error("load", "%s", dec.text.c_str());
                        throw std::runtime_error(dec.text);
                    }
                    worst_allowed = true;
                    log::warn("load", "%s", dec.text.c_str());
                } else {
                    log::info("load", "%s", dec.text.c_str());
                }
            }
            // /props reports the worst card's figures and verdict, not card 0's on a split
            status_.mem_worst_card = static_cast<int>(worst_card);
            const llama_card_memory_data& wcm = card_cms[worst_card];
            const SpillDecision&           wdec = card_decs[worst_card];
            const CardMemoryStatus&        wcs = card_cards[worst_card];
            status_.mem_card             = wcs.total;
            status_.mem_card_from_driver = wcs.driver;
            status_.mem_device_weights   = wcs.weights;
            status_.mem_device_context   = wcs.context;
            status_.mem_device_compute   = wcs.compute;
            status_.mem_cache_device     = wcs.cache;
            status_.mem_draft_device     = wcs.draft;
            status_.mem_other_clients    = wcs.other;
            status_.mem_used_known       = wcm.used_known;
            status_.mem_driver_used      = wcm.used;
            status_.mem_process_vram0    = wcm.process_vram0;
            status_.mem_spill_fits       = wdec.fits;
            status_.mem_spill_refused    = wdec.refuse;
            status_.mem_fit_n_ctx        = wdec.fit_n_ctx;
            status_.mem_fit_cache        = wdec.fit_cache;
            status_.mem_fit_cache_flag_mib = wdec.fit_cache_flag_mib;
            status_.mem_unlisted         = wcs.unlisted;
            status_.mem_growth_margin    = kSpillGrowthMarginBytes;
            status_.mem_cards            = std::move(card_cards);
            if (worst_rank == 2) status_.mem_spill_verdict = "refused";
            else if (worst_rank == 1) status_.mem_spill_verdict = "allowed-spill";
            else status_.mem_spill_verdict = "fits";
            const double mib = 1024.0 * 1024.0;
            const size_t dev = status_.mem_device_weights + status_.mem_device_context + status_.mem_device_compute;
            log::info("load", "device memory (libllama's accounting): weights %.0f MiB, context %.0f MiB, compute %.0f MiB = %.0f MiB of the card's %.0f MiB (%.1f %%); expert cache %.0f MiB on the card; draft/head %.0f MiB; process device outside the breakdown %.0f MiB; host buffers %.0f MiB; pinned expert banks %.0f MiB by design (disjoint from the host buffers: the cache's banks are allocated outside the breakdown; neither is a refusal term)",
                      status_.mem_device_weights / mib, status_.mem_device_context / mib, status_.mem_device_compute / mib,
                      dev / mib, status_.mem_card / mib, status_.mem_card ? 100.0 * dev / status_.mem_card : 0.0,
                      status_.mem_cache_device / mib, status_.mem_draft_device / mib, status_.mem_unlisted / mib,
                      status_.mem_host / mib, status_.mem_host_banks / mib);
            if (worst_allowed)
                log::warn("load", "the spill guard's verdict is allowed-spill: --llama-allow-spill %zu GiB covers the "
                          "%.1f GiB this start spills and the host can cover the budget (MemAvailable %.1f GiB)",
                          cfg.llama_allow_spill_gib,
                          static_cast<double>(card_decs[worst_card].overshoot) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(host_available) / (1024.0 * 1024.0 * 1024.0));
        }
        // The "runs" tier's start warning (operator 2026-11-23): no promise, and the operator
        // should read the downgrades, the CPU-side placements and the graph splits at start.
        // The downgrade keys are the process's; their occurrence count is the CPU-side path's
        // placements. Graph splits are the reserve's own counts (patch 0160).
        if (tier_ == AdmissionTier::Runs) {
            const auto dg = downgrades();
            int keys = static_cast<int>(dg.size());
            uint64_t occ = 0;
            for (const auto& d : dg) occ += d.second;
            llama_graph_stats gs{};
            llama_context_graph_stats(ctx_, &gs);
            log::warn("load", "%s",
                      runs_start_warning(tier_, keys, occ, gs.n_splits_pp, gs.n_splits_tg, dialect_).c_str());
        } else {
            log::info("load", "admission: %s", admission_tier_name(tier_));
        }
        // feyntalk W6a review finding 3: the material is NOT built here. The
        // load keeps the artifact path; the first GET or the first token-mode
        // request builds it once (thread-safe) and caches the serialized body.
        // /props reports the capability alone, so it never pays the build.
        gguf_path_ = cfg.gguf_path;
        std::string lane_desc = log::format("%d lane%s x %d ctx", lanes_, lanes_ == 1 ? "" : "s", n_ctx_);
        if (named_) {
            lane_desc = log::format("%d named lanes,", lanes_);
            for (int i = 0; i < lanes_; ++i) lane_desc += log::format(" %s%d", i == 0 ? "" : "+ ", cap_[static_cast<size_t>(i)]);
            lane_desc += log::format(" = %lld ctx in one pool", static_cast<long long>(pool));
        }
        // where the model runs: the picked cards with the backend device value, or
        // the CPU backend (--device CPU: no card was picked, none is named)
        const char* backend_label =
#ifdef ARCINT_LLAMA_SYCL
            "SYCL";
#else
            "OpenCL";
#endif
        const std::string placement =
            sel.cpu ? std::string("on the CPU backend (--device CPU)")
                    : log::format("on %s, %s %s %s", card_names.c_str(), backend_label, split ? "devices" : "device", dev_ids.c_str());
        log::info("load", "llama.cpp %s (%s, %.2f GiB) %s, in %.1f s; %s%s",
                  desc, arch, static_cast<double>(llama_model_size(model_)) / (1u << 30), placement.c_str(),
                  seconds_since(t_load), lane_desc.c_str(),
                  n_draft_ > 0 ? log::format("; %s drafts up to %d", dspark_ ? "DSpark" : dflash_ ? "DFlash2" : "MTP", n_draft_).c_str() : "");
        if (named_) {
            // one line per lane, and the pool they share
            for (int i = 0; i < lanes_; ++i)
                log::info("load", "lane %d '%s': cap %d tokens", i, cfg.lane_names[static_cast<size_t>(i)].c_str(),
                          cap_[static_cast<size_t>(i)]);
            log::info("load", "KV pool: %u tokens shared by %d lanes (kv_unified; %s)%s",
                      llama_n_ctx(ctx_), lanes_,
                      windows_ ? "a cell window per lane: a lane attends over its own cells"
                               : "a lane's attention runs over the pool's used cells, masked",
                      spec_ ? "; the draft context likewise" : "");
        }
        if (split)
            log::info("load", "layer split: layers 0-%d on %s, %d-%d and the output on %s (tensor_split %.1f/%.1f)%s",
                      cfg.llama_layer_split - 1, cards[0].name.c_str(), cfg.llama_layer_split, n_layer_gguf - 1,
                      cards[1].name.c_str(), static_cast<double>(tensor_split_[0]), static_cast<double>(tensor_split_[1]),
                      mtp_model_ != nullptr ? log::format("; the MTP model on %s", cards[static_cast<size_t>(std::max(0, cfg.llama_mtp_card))].name.c_str()).c_str() : "");
    }

    // W6a review findings 2/3: everything the gateway needs to render,
    // detokenise and parse, built LAZILY on the first GET or token-mode request
    // (once, under material_mu_; /props never pays it). The pieces are exactly
    // decode_one(id), so the gateway's text is the shadow's by construction;
    // the encoder tables wait for W6f. A material the canonical hash cannot
    // encode (a raw-byte vocabulary's token text is not valid UTF-8) leaves the
    // unit servable: one warn line, empty material, token mode off.
    void build_if_needed_locked() const {
        if (material_built_) return;
        material_built_ = true;
        if (material_failed_.load(std::memory_order_relaxed)) return;   // the load pre-flight refused it
        try {
            RendererMaterialParts parts;
            parts.model = {{"served_id", status_.served_id}, {"canonical_id", status_.id},
                           {"quant", status_.quant}, {"arch", status_.arch}};
            json pieces = json::array();
            const int n = static_cast<int>(llama_vocab_n_tokens(vocab_));
            for (int id = 0; id < n; ++id)
                pieces.push_back(base64_encode(tokenizer_->decode_one(id)));
            json eog = json::array();
            for (int id : eog_ids_) eog.push_back(id);
            parts.decode = {{"pieces_b64", std::move(pieces)},
                            {"eos", static_cast<int>(llama_vocab_eos(vocab_))},
                            {"eog_ids", std::move(eog)}};
            parts.encode        = read_encode_material(gguf_path_, vocab_);
            parts.chat_template = {{"text", template_src_}, {"source", template_source_}};
            // The think geometry: the served tag family's ids, and the extended
            // family's ids when this artifact answers to it (review finding 4).
            auto think_json = [&](const ThinkBlockIds& ids) {
                json out = json::array();
                for (const auto& pair : ids.open_close_ids) {
                    json open_ids = json::array(), close_ids = json::array();
                    if (pair.first >= 0) open_ids.push_back(pair.first);
                    if (pair.second >= 0) close_ids.push_back(pair.second);
                    out.push_back({{"open_ids", std::move(open_ids)},
                                   {"close_ids", std::move(close_ids)}});
                }
                return out;
            };
            const json think          = think_json(think_ids_qwen_);
            const json think_extended = think_json(think_ids_ext_);
            const bool think_ids = std::any_of(think_ids_qwen_.open_close_ids.begin(),
                                               think_ids_qwen_.open_close_ids.end(),
                                               [](const std::pair<int, int>& p) {
                                                   return p.first >= 0 || p.second >= 0;
                                               });
            const ToolCallTags& tags = tool_call_tags();
            // The call rows: the ids are the vocabulary's, read through the same
            // `special_ids` the token stream reads its own channel and message
            // ids with, so the material names no marker the stream does not.
            const CallMaterial calls = build_call_material(
                status_.dialect, tags,
                [&](std::string_view tag) { return tokenizer_->special_ids(tag); });
            parts.special_tokens = {{"think", think}, {"think_extended", think_extended}};
            parts.special_tokens.update(calls.special_tokens);
            parts.parser = {{"reasoning", think_ids ? "ids/1" : "tags/1"},
                            // The tag family this model's parser keys on. Harmony's framing is not
                            // Qwen's, so the set names it rather than claiming qwen's call rows.
                            {"tag_set", status_.dialect.harmony()  ? "harmony"
                                         : status_.dialect.extended() ? "extended"
                                                                     : "qwen"},
                            // The call form the body is, not a guess: the tag rows name
                            // "qwen3-coder/1", Harmony's framed blocks name "harmony/1".
                            {"tool_calls", calls.tool_calls}};
            std::string why;
            json material = assemble_renderer_material(parts, &why);
            if (material.is_null()) {
                material_failed_.store(true, std::memory_order_relaxed);
                log::warn("load", "renderer material: not built (%s); token mode is off on this unit",
                          why.c_str());
                return;
            }
            // Follow-ups 4/5: the serialization is inside this try (a dump that
            // refuses a string is a failed build, not an exception in the
            // endpoint), and the json tree is dropped here — the cached body and
            // the hash are all that stay resident; `material` dies at the end of
            // the try block.
            renderer_material_json_ = material.dump();
            renderer_hash_          = material.value("hash", std::string());
            log::info("load", "renderer material: %s (%d pieces, %zu raw tokens, %zu merges, %zu template bytes)",
                      renderer_hash_.c_str(), n,
                      parts.encode["tokens"].size(), parts.encode["merges"].size(),
                      template_src_.size());
        } catch (const std::exception& e) {
            material_failed_.store(true, std::memory_order_relaxed);
            renderer_material_json_.clear();
            renderer_hash_.clear();
            log::warn("load", "renderer material: not built (%s); token mode is off on this unit",
                      e.what());
        } catch (...) {
            material_failed_.store(true, std::memory_order_relaxed);
            renderer_material_json_.clear();
            renderer_hash_.clear();
            log::warn("load", "renderer material: not built (unknown error); token mode is off on this unit");
        }
    }

    ~LlamaBackend() override {
        // the trace's pending last graph, written before the context goes
        if (ctx_ != nullptr) llama_expert_route_trace_flush(ctx_);
        spec_.reset();   // its draft context reads the target's
#ifdef ARCINT_MTMD
        if (mctx_ != nullptr) mtmd_free(mctx_);
#endif
        if (ctx_ != nullptr) llama_free(ctx_);
        if (dflash_model_ != nullptr) llama_model_free(dflash_model_);
        if (mtp_model_ != nullptr) llama_model_free(mtp_model_);
        if (model_ != nullptr) llama_model_free(model_);
    }

    const ModelStatus& status() const override { return status_; }

    // GET /slots (--slots): the cells each sequence holds. Under mu_ — the
    // context is not thread-safe (one call at a time) — and this is the same
    // lock /props reads the loan state under. One llama_memory_seq_pos_max per
    // sequence, no traversal, and the numbers are copied out so the response's
    // JSON is built outside the lock. A running generation holds mu_ for one
    // llama_decode at a time (the counters move inside it), so the read waits
    // for one batch, never for a whole request, and it never touches the slot
    // pool's lock. One batch can be long: a prefill chunk is one llama_decode
    // (Flash-Next's 8,192-token chunks take seconds), so a /slots call made during
    // a prefill answers when that chunk ends. For a hybrid model the value is
    // the min of the attention and recurrent caches' maxima (the reusable prefix).
    std::vector<int> kv_positions() const override {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<int>            out;
        if (ctx_ == nullptr) return out;
        llama_memory_t mem = llama_get_memory(ctx_);
        out.resize(static_cast<size_t>(std::max(0, lanes_)));
        for (int s = 0; s < lanes_; ++s)
            out[static_cast<size_t>(s)] = static_cast<int>(llama_memory_seq_pos_max(mem, s)) + 1;
        return out;
    }

    bool capture_slot_state(int slot, const std::vector<int>& expected_tokens,
                            std::vector<uint8_t>& out,
                            std::vector<int>& captured_tokens) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctx_ == nullptr || slot < 0 || slot >= lanes_ || expected_tokens.empty()) return false;
        const auto& have = slot_tokens_[static_cast<size_t>(slot)];
        if (have.empty()) return false;
        // The slot's tokens may have an engine-prepended BOS when add_bos is on,
        // and may be 1 token shorter than prompt+output when a stop string ended
        // the turn before decoding the last emitted token.
        size_t offset = 0;
        const llama_token bos = vocab_ ? llama_vocab_bos(vocab_) : LLAMA_TOKEN_NULL;
        if (vocab_ && llama_vocab_get_add_bos(vocab_) && bos != LLAMA_TOKEN_NULL &&
            have.front() == bos && expected_tokens.front() != bos) {
            offset = 1;
        }
        const size_t have_body = have.size() >= offset ? have.size() - offset : 0;
        const size_t min_body  = expected_tokens.size() > 1 ? expected_tokens.size() - 1 : expected_tokens.size();
        if (have_body < min_body) return false;
        const size_t cmp_len = std::min(have_body, expected_tokens.size());
        if (!std::equal(expected_tokens.begin(),
                        expected_tokens.begin() + static_cast<long>(cmp_len),
                        have.begin() + static_cast<long>(offset))) {
            return false;
        }
        const size_t sz = llama_state_seq_get_size(ctx_, slot);
        // Cap at 2 GiB so a huge full-context FP16 KV cannot OOM the host.
        static constexpr size_t kMaxSnapshotBytes = 2ull << 30;
        if (sz == 0 || sz > kMaxSnapshotBytes) return false;
        out.resize(sz);
        if (llama_state_seq_get_data(ctx_, out.data(), sz, slot) != sz) {
            out.clear();
            return false;
        }
        captured_tokens = have;
        return true;
    }

    bool restore_slot_state(int slot, const std::vector<int>& tokens,
                            const std::vector<uint8_t>& state) override {
        std::lock_guard<std::mutex> lk(mu_);
        return restore_slot_state_locked(slot, tokens, state);
    }
#ifdef ARCINT_LLAMA_SLOT_LOAN
    // /props reads this under the context's lock: "off"/"armed"/"out"/"poisoned"/
    // "broken". A poisoned or broken state exits the process (patch 0068's
    // llama_loan_book::poison_exit, operator 2026-10-29), so a live server
    // reports at worst "out" for a moment or "armed".
    std::vector<std::pair<std::string, uint64_t>> downgrades() const override {
#ifdef ARCINT_LLAMA_SYCL
#if defined(ARCINT_LLAMA_SYCL_DOWNGRADES) && defined(ARCINT_LLAMA_PLACEMENT)
        return collect_downgrades({ ggml_backend_sycl_downgrades, llama_placement_downgrades });
#elif defined(ARCINT_LLAMA_SYCL_DOWNGRADES)
        return collect_downgrades({ ggml_backend_sycl_downgrades });
#elif defined(ARCINT_LLAMA_PLACEMENT)
        return collect_downgrades({ llama_placement_downgrades });
#else
        return {};
#endif
#else
#ifdef ARCINT_LLAMA_PLACEMENT
        // 0111: the weights the card declined at load, in host memory (the main model's,
        // the MTP head's and the drafter's together: the counts are the process's)
        return collect_downgrades({ ggml_backend_opencl_downgrades, llama_placement_downgrades });
#else
        return collect_downgrades({ ggml_backend_opencl_downgrades });
#endif
#endif
    }

    std::string slot_loan_state() const override {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctx_ == nullptr) return "off";
        const char * st = llama_context_slot_loan_state(ctx_);
        return st != nullptr ? st : "off";
    }
    std::string mtp_cost_table() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return spec_ ? spec_->mtp_cost_table() : std::string();
    }
#endif
    Tokenizer&         tokenizer() override { return *tokenizer_; }
    // The ids read once at load; the reasoning split and the sampler's tracker
    // decide the block's roles by them.
    ThinkBlockIds think_block_ids(ChatDialect dialect) const override { return think_ids_for(dialect); }
    const ThinkBlockIds& think_ids_for(ChatDialect dialect) const {
        switch (dialect.kind) {
            case ChatDialect::Extended: return think_ids_ext_;
            case ChatDialect::Gemma4: return think_ids_gemma_;
            case ChatDialect::Inkling: return think_ids_inkling_;
            case ChatDialect::Harmony: return think_ids_harmony_;
            case ChatDialect::MuseGlimmer: return think_ids_muse_glimmer_;
            case ChatDialect::Dory2: return think_ids_qwen_;
            case ChatDialect::Neutral: return think_ids_neutral_;
            default: return think_ids_qwen_;
        }
    }

    // feyntalk W6a review findings 2/3 and W6 follow-ups 2/3/4/5: capability
    // without a build (read by /props), the build-capable hash (the request),
    // the cached hash by try_lock (props never waits a build out), and the
    // cached serialized body (the endpoint). The json tree is not kept.
    bool renderer_capable() const override {
        return !status_.tts && !material_failed_.load(std::memory_order_relaxed);
    }
    std::string renderer_hash() const override {
        std::lock_guard<std::mutex> lk(material_mu_);
        build_if_needed_locked();
        return renderer_hash_;
    }
    std::string renderer_hash_cached() const override {
        std::unique_lock<std::mutex> lk(material_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return {};   // a build holds it: /props reports null, does not wait
        if (!material_built_ || material_failed_.load(std::memory_order_relaxed)) return {};
        return renderer_hash_;
    }
    const std::string& renderer_material_json() const override {
        static const std::string kEmpty;
        std::lock_guard<std::mutex> lk(material_mu_);
        build_if_needed_locked();
        if (material_failed_.load(std::memory_order_relaxed) || renderer_material_json_.empty())
            return kEmpty;
        return renderer_material_json_;
    }

    // Whether tool-call arguments reach the template as an object: the template's
    // own requirement, or the dialect's rule (ChatDialect::replays_arguments_as_object)
    bool object_arguments() const {
        return template_->original_caps().requires_object_arguments || dialect_.replays_arguments_as_object();
    }

    json template_caps() const override {
        const minja::chat_template_caps& c = template_->original_caps();
        return json{{"supports_tools", c.supports_tools},
                    {"supports_tool_calls", c.supports_tool_calls},
                    {"supports_tool_responses", c.supports_tool_responses},
                    {"supports_system_role", c.supports_system_role},
                    {"supports_parallel_tool_calls", c.supports_parallel_tool_calls},
                    // The pin's own name (common/jinja/caps.h supports_object_arguments,
                    // chat.cpp: true -> tool-call arguments go to the template as an
                    // object). minja calls the same fact requires_object_arguments.
                    {"supports_object_arguments", object_arguments()},
                    {"supports_string_content", !c.requires_typed_content},
                    {"supports_typed_content", c.requires_typed_content},
                    {"supports_preserve_reasoning", template_src_.find("reasoning_content") != std::string::npos},
                    // Not the same fact: the template reads the preserve_thinking
                    // variable (the coder template's own switch), whether or not
                    // it renders reasoning_content at all.
                    // The template reads preserve_thinking, or Dory 2.0's inverse
                    // truncate_history_thinking which template_context translates from it.
                    {"supports_preserve_thinking", template_src_.find("preserve_thinking") != std::string::npos ||
                                                        is_dory2_template(template_src_)},
                    // The reasoning_effort levels the template takes (the ones it
                    // quotes), from the scan the render maps a client's level with;
                    // empty for a template that does not read the variable.
                    {"reasoning_effort_levels", template_reasoning_effort_levels(template_src_)},
                    // The closed set the template guards the variable with (Qwen4's: it raises on
                    // any other name): the route maps a level into it, or answers a 400 naming it.
                    {"reasoning_effort_set", template_reasoning_effort_set(template_src_)},
                    // A template with its own effort map that raises on an unknown name
                    // (Inkling's): the request's level is checked against the list above
                    // and refused with a 400 naming it, before the render.
                    {"reasoning_effort_strict", is_inkling_template(template_src_)},
                    // The vocab's BOS rule: the generation prepends BOS when the
                    // rendered template did not write it, and /tokenize's count
                    // applies the same rule. A proxy reads it here.
                    {"add_bos", llama_vocab_get_add_bos(vocab_)},
                    // Where the template text came from: "gguf" (embedded), "file"
                    // (--chat-template-file) or "chatml-fallback" (none carried).
                    {"template_source", template_source_}};
    }

    std::string render_chat(const ChatRequest& req) const override {
        minja::chat_template_inputs inputs;
        inputs.messages = chat_messages_json(req, object_arguments(), dialect_.names_tool_results(),
                                            dialect_.replays_reasoning_as_thinking());
        inputs.tools    = chat_tools_json(req);
        inputs.add_generation_prompt = true;
        // The one construction of the template context (core/chat.cpp): the
        // typed switches plus the chat_template_kwargs passthrough, with the
        // keys minja's own context sets already refused by parse, and the
        // reasoning_effort level mapped to the set this template accepts. A request
        // that sent neither leaves extra_context unset, byte-identical to the
        // render before the passthrough existed.
        std::string ctx_error;
        const json  extra = template_context(req, ctx_error, template_src_);
        if (!ctx_error.empty()) log::warn("req", "%s", ctx_error.c_str());
        if (!extra.empty()) inputs.extra_context = extra;
        minja::chat_template_options opts;
        opts.apply_polyfills = false;   // the GGUF's template is the contract (§3.7)
        return template_->apply(inputs, opts);
    }

    // Every return of generate() (and a throw), the trace's last graph
    FinishReason generate(const GenerationInput& in, int slot, const TokenCallback& on_piece,
                          GenerationStats& stats) override {
        // the flush is a llama_context call: take mu_ like every other one.
        // The catch in generate_spec releases mu_ before this destructor runs.
        struct TraceFlush {
            llama_context * ctx;
            std::mutex     * mu;
            ~TraceFlush() {
                if (ctx != nullptr) {
                    std::lock_guard<std::mutex> lk(*mu);
                    llama_expert_route_trace_flush(ctx);
                }
            }
        } trace_flush_{ctx_, &mu_};
        // The per-request identity of the work is set BEFORE the arms below hand the request to
        // another path: a drafter arm (generate_spec) returns from its own function, and a line
        // naming the loop's pass count must not depend on which arm answered (a served MTP arm
        // used to lose the count: the arm returned before this was set).
#ifdef ARCINT_LLAMA_LOOP_PASSES
        // the looped 27B: the count this request runs at, the same way dory names its loop count in
        // the response's stats line. The context holds it for the life of the process, so a request
        // cannot ask for another one, and with the switch off it is the engine's default.
        if (loop_.passes > 0) stats.loop_passes = loop_.passes;
#endif
        if (!in.images.empty()) return generate_mm(in, slot, on_piece, stats);
        if (spec_) return generate_spec(in, slot, on_piece, stats);
        const int seq = std::min(std::max(slot, 0), lanes_ - 1);
        const int cap = cap_[static_cast<size_t>(seq)];   // the lane's context
        const std::vector<int> prompt = prompt_tokens(in);
        stats.prompt_tokens = static_cast<int>(prompt.size());
        // the count this request is served at, named in the response even where it ends before a decode
        if (dory_turn_) stats.dory_loops = dory_run_loops(in.dory_loops, status_.dory.loops);
        if (prompt.empty()) return FinishReason::Stop;
        if (static_cast<int>(prompt.size()) >= cap) {
            log::warn("slot", "lane %d: prompt of %zu tokens does not fit n_ctx %d", seq, prompt.size(), cap);
            return FinishReason::Length;
        }

        uint64_t seed = in.sampler.seed;
        if (!in.sampler.seeded) {
            std::random_device rd;
            seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        }
        Sampler sampler(in.sampler, seed);
        sampler.set_prompt(prompt);
        prepare_think_ctx(in.sampler, cap, stats.prompt_tokens, sampler);
        prepare_think_mask(in, sampler);
        prepare_loop_guard(in, sampler);
        const auto tool_grammar = prepare_tool_grammar(in, prompt, sampler);

        std::vector<int>&  have = slot_tokens_[static_cast<size_t>(seq)];
        std::vector<float> logits(n_vocab_);

        // arcint.priority == "background": preserve the lane's interactive KV
        // state, token list, and checkpoints across this background turn.
        PreserveKvGuard preserve_kv(*this, seq, in.preserve_kv);

        // ------------------------------------------------------------ prefill
        const auto t_prefill = clock_type::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            preserve_kv.capture_locked();
            if (!in.preserve_kv && in.cache_prompt && in.restore_kv_state &&
                !in.restore_kv_state->empty() && !in.restore_kv_tokens.empty()) {
                const size_t cur_common = kv_prefix_common(have, prompt, prompt.size(), true);
                if (cur_common < in.restore_kv_tokens.size()) {
                    restore_slot_state_locked(seq, in.restore_kv_tokens, *in.restore_kv_state);
                }
            }
#ifdef ARCINT_LLAMA_SLOT_LOAN
            // A previous request's scope failed and left a loan out: its slots
            // are not the file's, so answer no request until the operator
            // restarts. Read under mu_: the loan's state is the context's, and
            // the scope that changes it runs under the same lock (finding 8).
            if (!slot_loan::request_start_ok(llama_context_slot_loan_out(ctx_)))
                throw std::runtime_error(log::format("the slot loan's state is %s; refusing this request (a lent slot must never be read as an expert)",
                                                     llama_context_slot_loan_state(ctx_) ? llama_context_slot_loan_state(ctx_) : "unusable"));
#endif
            // --llama-dory-max-loops: a slot whose cells were written at another count is dropped before the
            // match, so the whole prompt is prefilled at this request's count
            dory_prepare_locked(seq, in, have, stats);
            // The longest prefix this lane still holds is reused, unless the
            // request said cache_prompt false; one token is always run, for its
            // logits. A recurrent state cannot step back: where llama.cpp
            // refuses the partial removal the lane resumes from its newest
            // checkpoint inside the prefix, else it starts over. A request with
            // cache_prompt false never resumes from a checkpoint.
            size_t common = kv_prefix_common(have, prompt, prompt.size(), in.cache_prompt);
            if (common == prompt.size()) --common;
            llama_memory_t mem = llama_get_memory(ctx_);
            if (common < have.size()) {
                // --llama-swa-window: a window-sized SWA cache's trim is exact
                // only when its retained history reaches the next query's
                // window; otherwise llama.cpp's seq_rm would succeed and leave
                // the window short, so the lane resumes from a checkpoint there
                // (core/swa_window.h)
                const bool swa_ok = !(swa_window_ && n_swa_ > 0) ||
                                    swa_window_trim_complete(n_swa_, llama_memory_attn_seq_pos_min(mem, seq), common);
                if (!swa_ok || !llama_memory_seq_rm(mem, seq, static_cast<llama_pos>(common), -1)) {
                    const size_t       prefix = common;
                    PrefixCheckpoint   ck     = PrefixCheckpoint::none;
                    const Checkpoint*  c      = in.cache_prompt ? restore_ckpt_locked(seq, common) : nullptr;
                    if (c != nullptr && llama_memory_seq_rm(mem, seq, static_cast<llama_pos>(c->n_tokens), -1)) {
                        common = c->n_tokens;
                        ck     = PrefixCheckpoint::restored;
                    } else {
                        if (c != nullptr) ck = PrefixCheckpoint::cut_refused;
                        llama_memory_seq_rm(mem, seq, -1, -1);
                        common = 0;
                    }
                    log::warn("slot", "%s", prefix_reuse_refused_line(seq, have.size(), prefix, swa_ok, false, ck,
                                                                      common, prompt.size(), common).c_str());
                }
            }
            drop_ckpts_after_locked(seq, common);
            have.resize(common);
            stats.cache_hit_tokens = static_cast<int>(common);
            // all but the last token, checkpointed along the way; the last
            // runs alone, for its logits
            const size_t n_pre = prompt.size() - 1;
            if (!prefill_with_loan_locked(prompt, common, n_pre, have, [&](const std::vector<int>& p, size_t f, size_t e, std::vector<int>& h) {
                    return prefill_locked(seq, p, f, e, h, [&](const int* t, size_t n, size_t at) {
                        return decode_locked(seq, t, n, at, false);
                    }, in);
                })) {
                stats.prompt_tokens_prefilled = prefilled_so_far(have, common);
                stats.abort_cause            = abort_cause_of(in);
                stats.prefill_seconds        = seconds_since(t_prefill);
                return FinishReason::Abort;   // the slot is freed by the caller at once
            }
            if (stop_requested(in) || (in.peer_alive && !in.peer_alive())) {
                // the prefill finished; the slot line reports the full prompt
                stats.abort_cause     = abort_cause_of(in);
                stats.prefill_seconds = seconds_since(t_prefill);
                return FinishReason::Abort;
            }
            const FtracePhase ftp(GGML_FTRACE_PHASE_DECODE);
            if (!decode_locked(seq, &prompt.back(), 1, n_pre, true))
                throw std::runtime_error("llama_decode failed during prefill");
            have.push_back(prompt.back());
            copy_logits_locked(logits);
        }
        stats.prefill_seconds = seconds_since(t_prefill);

        // ------------------------------------------------------------- decode
        const auto t_decode = clock_type::now();
        ggml_stage_mark(9, static_cast<int64_t>(in.sampler.temperature * 1000.0f + 0.5f));
        FinishReason reason = FinishReason::Stop;
        const auto   t_s0   = clock_type::now();
        clock_type::time_point last_peer = t_s0 - std::chrono::seconds(1);   // first check at once
        int          next   = sampler.sample(logits.data(), n_vocab_);
        stats.decode_sample_seconds += seconds_since(t_s0);
        auto is_stop_token = [&](int tok) { return is_stop(in.sampler, tok); };
        float* row = logits.data();   // the row the sampler works on (ARCINT_LOGITS_INPLACE: llama's own)
        while (true) {
            // The stop signal and the client's connection, at the token
            // boundary: a signal ends the request rather than waiting out a
            // long decode, and a close is seen even while the text is buffered
            // for tool-call parsing (DESIGN §3.7).
            if (stop_requested(in) || peer_gone(in, last_peer)) {
                stats.abort_cause = abort_cause_of(in);
                reason            = FinishReason::Abort;
                break;
            }
            // loop-guard: the answer phase looped after a slap; the token was
            // sampled but must not be emitted, so the turn ends here.
            if (sampler.loop_abort()) {
                reason = FinishReason::Loop;
                break;
            }
            if (is_stop_token(next)) break;
            // max_tokens and the lane's context (exec/spec_depth.h)
            if (!plain_may_emit(cap, have.size(), in.sampler.max_tokens, stats.completion_tokens)) {
                reason = FinishReason::Length;
                break;
            }
            ++stats.completion_tokens;
            const auto    t_emit = clock_type::now();
            const std::string piece = tokenizer_->decode_one(next);
            ggml_stage_mark(5, next);
            const Control ctl    = on_piece(piece, next);
            ggml_stage_mark(6, 0);
            stats.decode_emit_seconds += seconds_since(t_emit);
            sampler.observe(next, piece);
            ggml_stage_mark(7, 0);
            if (ctl != Control::Continue) {
                reason = ctl == Control::Cancel ? FinishReason::Abort : FinishReason::Stop;
                break;
            }
            const auto t_fwd = clock_type::now();
            // ARCINT_GREEDY_DEVICE (default on; one lane): a greedy draw without a mask or penalty in its way takes
            // the row's argmax from the card and leaves the row there
            static const bool greedy_device = [] { const char* e = std::getenv("ARCINT_GREEDY_DEVICE"); return e == nullptr || std::atoi(e) != 0; }();   // default on, =0 turns it off
            // ARCINT_MASK_DEV (off): a greedy draw with a mask (the think-block's end-of-generation/stop/open
            // ids, the loop-guard door's ids) takes the card's masked argmax - the first index of the largest
            // unmasked logit (llama.cpp 0612) - and leaves the row there; the row is read when the device
            // cannot answer (a penalty, a grammar, a forced token, an all-masked row). ARCINT_MASK_DEV_CHECK
            // reads the row too and compares the masked argmax against the host rule, tolerance 0.
            static const bool mask_dev = [] { const char* e = std::getenv("ARCINT_MASK_DEV"); return e != nullptr && std::atoi(e) != 0; }();
            static const bool mask_dev_check = [] { const char* e = std::getenv("ARCINT_MASK_DEV_CHECK"); return e != nullptr && std::atoi(e) != 0; }();
            bool mask_hint = false;
            std::vector<uint32_t> mask_words;
            if (mask_dev && lanes_ == 1 && sampler.device_mask_eligible()) {
                std::vector<int> mids;
                if (sampler.device_mask_ids(mids)) {
                    mask_words = lgc::mask_bits_for_ids(mids, static_cast<size_t>(n_vocab_));
                    mask_hint   = true;
                }
            }
            const bool hint = greedy_device && lanes_ == 1 && sampler.hint_eligible();
            ++stats.logits_steps;   // one decision a step, however it is answered
            int        best = -1;
            {
                std::lock_guard<std::mutex> lk(mu_);
                // the argmax-only flag is this scope's: a decode that throws leaves it cleared (a cost, not a
                // wrong value; llama_get_logits_late still returns the row)
                LogitsArgmaxScope<llama_context, llama_set_logits_argmax_only> argmax_only(ctx_);
                if (mask_hint) llama_set_logits_argmax_mask(ctx_, mask_words.data(), static_cast<int32_t>(mask_words.size()));
                const FtracePhase ftp(GGML_FTRACE_PHASE_DECODE);
                ggml_stage_mark(1, static_cast<int64_t>(have.size()));
                if (mask_hint || hint) argmax_only.arm();
                const bool ok = decode_locked(seq, &next, 1, have.size(), true);
                argmax_only.clear();
                if (mask_hint) llama_set_logits_argmax_mask(ctx_, nullptr, 0);
                if (!ok) throw std::runtime_error("llama_decode failed during decode");
                ggml_stage_mark(2, 0);
                have.push_back(next);
                if (mask_hint || hint) {
                    best = llama_get_logits_argmax(ctx_);
                    ggml_stage_mark(8, 2);
                }
                if (best < 0) {
                    // the device did not answer (all masked for the masked fold, or the backend cannot): the row
                    row = logits_row_locked(logits);
                    ++stats.logits_rows_pulled;
                    if (mask_hint) ++mask_dev_rows_;
                }
            }
            stats.decode_forward_seconds += seconds_since(t_fwd);
            const auto t_s = clock_type::now();
            if (best >= 0) {
                if (mask_hint) {
                    ++mask_dev_draws_;
                    if (mask_dev_check) {
                        // the row as well, and the masked argmax of it against the card's
                        std::lock_guard<std::mutex> lk(mu_);
                        const float* l = llama_get_logits_late(ctx_);
                        if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                        if (lgc::masked_argmax(l, static_cast<size_t>(n_vocab_), mask_words.data(), mask_words.size()) != best)
                            ++mask_dev_mismatch_;
                        ++stats.logits_rows_pulled;   // the cross-check pulls the row it checks against
                    }
                    bool taken = false;
                    next       = sampler.sample_hint_masked(best, n_vocab_, taken);
                    if (taken) {
                        ++stats.logits_rows_device;
                    } else {
                        std::lock_guard<std::mutex> lk(mu_);
                        const float* l = llama_get_logits_late(ctx_);
                        if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                        std::copy(l, l + n_vocab_, logits.begin());
                        next = sampler.sample_rest(logits.data(), n_vocab_);
                        ++mask_dev_rows_;
                        ++stats.logits_rows_pulled;
                    }
                } else {
                ++greedy_device_draws_;
                static const bool check = [] { const char* e = std::getenv("ARCINT_GREEDY_DEVICE_CHECK"); return e != nullptr && std::atoi(e) != 0; }();
                if (check) {
                    // the row as well, and the sampler's own argmax of it against the card's
                    std::lock_guard<std::mutex> lk(mu_);
                    const float* l = llama_get_logits_late(ctx_);
                    if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                    if (Sampler::argmax(l, n_vocab_) != best) ++greedy_device_mismatch_;
                    ++stats.logits_rows_pulled;   // the cross-check pulls the row it checks against
                }
                bool taken = false;
                next       = sampler.sample_hint(best, n_vocab_, taken);
                if (taken) {
                    ++stats.logits_rows_device;   // the decision carried the id; no row left the card for it
                } else {
                    // the sampler needs the row after all (a mask kills the argmax): read it now
                    std::lock_guard<std::mutex> lk(mu_);
                    const float* l = llama_get_logits_late(ctx_);
                    if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                    std::copy(l, l + n_vocab_, logits.begin());
                    next = sampler.sample_rest(logits.data(), n_vocab_);
                    ++greedy_device_rows_;
                    ++stats.logits_rows_pulled;
                }
                }
            } else {
                next = sampler.sample(row, n_vocab_);   // the row this step pulled, counted above
            }
            ggml_stage_mark(4, next);
            stats.decode_sample_seconds += seconds_since(t_s);
        }
        stats.decode_seconds = seconds_since(t_decode);
        report_tool_grammar(seq, tool_grammar.get(), sampler, stats);
        report_loop_guard(seq, sampler, stats);
        log_expert_cache(seq);
        if (greedy_device_draws_ > 0) {
            log::info("slot", "lane %d: greedy device path: %ld draws from the card's argmax, %ld needed the row, %ld argmax mismatches (checked only with ARCINT_GREEDY_DEVICE_CHECK=1)",
                      seq, greedy_device_draws_, greedy_device_rows_, greedy_device_mismatch_);
            greedy_device_draws_ = greedy_device_rows_ = greedy_device_mismatch_ = 0;
        }
        if (mask_dev_draws_ > 0) {
            log::info("slot", "lane %d: masked device path: %ld draws from the card's masked argmax, %ld needed the row, %ld mismatches (checked only with ARCINT_MASK_DEV_CHECK=1)",
                      seq, mask_dev_draws_, mask_dev_rows_, mask_dev_mismatch_);
            mask_dev_draws_ = mask_dev_rows_ = mask_dev_mismatch_ = 0;
        }
        // 0129p: the request's end (a served request is not ended by seq_rm: the cache keeps
        // the prefix for reuse, so the stream's counts need this call). One line per request.
        llama_memory_request_end(llama_get_memory(ctx_));
        return reason;
    }

#ifdef ARCINT_MTMD
    // The multimodal branch: mtmd's encode->decode of the rendered prompt
    // (text chunks as tokens, image chunks as the projector's embeddings),
    // then the same plain sampler loop. It is a self-contained lane path: the
    // lane's KV is cleared and no prefix cache, checkpoint or drafter applies
    // -- an image is not tokenisable text, and this path is measured apart
    // from the language services' (docs/milestone-1.2.0.md §3, recorded as a
    // limitation; the language path is untouched).
    FinishReason generate_mm(const GenerationInput& in, int slot, const TokenCallback& on_piece,
                             GenerationStats& stats) {
        if (mctx_ == nullptr) throw InputError("image parts without --mmproj");
        const int seq = std::min(std::max(slot, 0), lanes_ - 1);
        const int cap = cap_[static_cast<size_t>(seq)];
        if (in.images.size() > kMaxImages)
            throw InputError(log::format("%zu images; a request carries at most %zu", in.images.size(), kMaxImages));

        // the bitmaps, in the order their markers appear; freed on every exit
        std::vector<mtmd_bitmap*> bitmaps;
        struct BitmapsGuard {
            std::vector<mtmd_bitmap*>& v;
            ~BitmapsGuard() { for (mtmd_bitmap* b : v) mtmd_bitmap_free(b); }
        } bitmaps_guard{bitmaps};
        for (const ImagePart& im : in.images) {
            std::vector<unsigned char> bytes;
            std::string                err;
            if (!read_image_url(im.url, bytes, err)) throw InputError(err);
            int w = 0, h = 0, comp = 0;
            if (bytes.size() > static_cast<size_t>(INT32_MAX) ||
                stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp) == 0)
                throw InputError(log::format("image_url: not a readable image (%zu bytes)", bytes.size()));
            if (w <= 0 || h <= 0 || static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels)
                throw InputError(log::format("image_url: %d x %d pixels; at most %llu pixels an image",
                                             w, h, static_cast<unsigned long long>(kMaxImagePixels)));
            mtmd_helper_bitmap_wrapper wr = mtmd_helper_bitmap_init_from_buf(
                mctx_, bytes.data(), bytes.size(), /*placeholder*/ false, mtmd_helper_init_opt_default());
            if (wr.bitmap == nullptr)
                throw InputError(log::format("libmtmd could not decode the image (%zu bytes)", bytes.size()));
            bitmaps.push_back(wr.bitmap);   // its video_ctx is null: no --video input
        }

        mtmd_input_text text{ in.prompt.c_str(), in.prompt.size(), /*add_special*/ true, /*parse_special*/ true };
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        if (chunks == nullptr) throw std::runtime_error("libmtmd could not make the chunk list");
        const int rc = mtmd_tokenize(mctx_, chunks, &text, bitmaps.data(), bitmaps.size());
        if (rc != 0) {
            mtmd_input_chunks_free(chunks);
            throw InputError(log::format("libmtmd tokenize failed (%d): %zu images against %zu markers in the prompt",
                                         rc, bitmaps.size(), marker_count(in.prompt)));
        }
        // Every token, text or image, takes a KV cell; the positions (M-RoPE
        // counts an image by its grid, not its tokens) are fewer, so the lane's
        // budget is the token count (DESIGN §3.8: refused, never truncated).
        const size_t n_tok = mtmd_helper_get_n_tokens(chunks);
        stats.prompt_tokens = static_cast<int>(n_tok);
        if (cap > 0 && static_cast<int>(n_tok) >= cap) {
            mtmd_input_chunks_free(chunks);
            throw ContextOverflowError(static_cast<int>(n_tok), cap);
        }
        // The projector's eval below is one call, so the prefill's cancellation
        // boundary is before it and after it; the decode loop checks its own.
        if (stop_requested(in) || (in.peer_alive && !in.peer_alive())) {
            stats.abort_cause             = abort_cause_of(in);
            stats.prompt_tokens_prefilled = 0;   // nothing reached the model yet
            mtmd_input_chunks_free(chunks);
            return FinishReason::Abort;
        }

        uint64_t seed = in.sampler.seed;
        if (!in.sampler.seeded) {
            std::random_device rd;
            seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        }
        Sampler sampler(in.sampler, seed);
        const std::vector<int> prompt_text_ids = prompt_ids_raw(in, *tokenizer_);
        sampler.set_prompt(prompt_text_ids);
        prepare_think_ctx(in.sampler, cap, stats.prompt_tokens, sampler);
        prepare_think_mask(in, sampler);
        prepare_loop_guard(in, sampler);
        const auto tool_grammar = prepare_tool_grammar(in, prompt_text_ids, sampler);

        std::vector<int>&  have   = slot_tokens_[static_cast<size_t>(seq)];
        std::vector<float> logits(n_vocab_);
        llama_pos          n_past = 0;
        stats.cache_hit_tokens = 0;

        const auto t_pre = clock_type::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            llama_memory_seq_rm(llama_get_memory(ctx_), seq, -1, -1);
            have.clear();
            ckpts_[static_cast<size_t>(seq)].clear();   // the lane's KV is gone, so are its checkpoints
            const int r = mtmd_helper_eval_chunks(mctx_, ctx_, chunks, 0, seq, n_batch_, /*logits_last*/ true, &n_past);
            if (r != 0) {
                // a partial prefill leaves cells behind while `have` is empty;
                // the lane's next text request would start at position 0 on top
                // of them, so the lane is cleared before the error goes out
                llama_memory_seq_rm(llama_get_memory(ctx_), seq, -1, -1);
                mtmd_input_chunks_free(chunks);
                throw std::runtime_error("mtmd_helper_eval_chunks failed");
            }
            copy_logits_locked(logits);
            have.assign(static_cast<size_t>(std::max<llama_pos>(n_past, 0)), 0);
        }
        mtmd_input_chunks_free(chunks);
        stats.prefill_seconds = seconds_since(t_pre);
        if (stop_requested(in) || (in.peer_alive && !in.peer_alive())) {
            // the projector's prefill finished: the full prompt was prefilled
            stats.abort_cause = abort_cause_of(in);
            return FinishReason::Abort;
        }

        const auto   t_decode = clock_type::now();
        FinishReason reason   = FinishReason::Stop;
        const auto   t_s0     = clock_type::now();
        clock_type::time_point last_peer = t_s0 - std::chrono::seconds(1);   // first check at once
        int          next     = sampler.sample(logits.data(), n_vocab_);
        stats.decode_sample_seconds += seconds_since(t_s0);
        auto is_stop_token = [&](int tok) { return is_stop(in.sampler, tok); };
        while (true) {
            // A stop signal or a gone client at the token boundary, as the
            // plain loop (DESIGN §3.7).
            if (stop_requested(in) || peer_gone(in, last_peer)) {
                stats.abort_cause = abort_cause_of(in);
                reason            = FinishReason::Abort;
                break;
            }
            // loop-guard: as the plain loop, the answer phase looped after a
            // slap and no further token is emitted.
            if (sampler.loop_abort()) {
                reason = FinishReason::Loop;
                break;
            }
            if (is_stop_token(next)) break;
            if (in.sampler.max_tokens >= 0 && stats.completion_tokens >= in.sampler.max_tokens) {
                reason = FinishReason::Length;
                break;
            }
            if (static_cast<int>(n_tok) + stats.completion_tokens + 1 >= cap) {   // cells, not positions
                reason = FinishReason::Length;
                break;
            }
            ++stats.completion_tokens;
            const auto    t_emit = clock_type::now();
            const std::string piece = tokenizer_->decode_one(next);
            ggml_stage_mark(5, next);
            const Control ctl    = on_piece(piece, next);
            ggml_stage_mark(6, 0);
            stats.decode_emit_seconds += seconds_since(t_emit);
            sampler.observe(next, piece);
            ggml_stage_mark(7, 0);
            if (ctl != Control::Continue) {
                reason = ctl == Control::Cancel ? FinishReason::Abort : FinishReason::Stop;
                break;
            }
            const auto t_fwd = clock_type::now();
            {
                std::lock_guard<std::mutex> lk(mu_);
                const FtracePhase ftp(GGML_FTRACE_PHASE_DECODE);
                ggml_stage_mark(1, static_cast<int64_t>(have.size()));
                if (!decode_locked(seq, &next, 1, have.size(), true))
                    throw std::runtime_error("llama_decode failed during decode");
                ggml_stage_mark(2, 0);
                copy_logits_locked(logits);
                ++stats.logits_steps;   // the multimodal text loop reads its row every step, as before
                ++stats.logits_rows_pulled;
                have.push_back(next);
            }
            stats.decode_forward_seconds += seconds_since(t_fwd);
            const auto t_s = clock_type::now();
            next           = sampler.sample(logits.data(), n_vocab_);
            ggml_stage_mark(4, next);
            stats.decode_sample_seconds += seconds_since(t_s);
        }
        stats.decode_seconds = seconds_since(t_decode);
        report_tool_grammar(seq, tool_grammar.get(), sampler, stats);
        report_loop_guard(seq, sampler, stats);
        return reason;
    }

    // /v1/audio/speech: one enrolled profile's waveform (docs/milestone-1.2.0.md
    // A4, D5). arcint's own sampler picks the backbone's semantic token from the
    // logits of the embedding batch the helper decodes; the helper's pipeline
    // turns the token into frames and a WAV. It is a self-contained lane path:
    // the lane's KV is cleared before and after, and no prefix cache, checkpoint
    // or drafter applies (the stream is codec tokens, not text).
    //
    // Differences from the reference (tools/tts/tts.cpp):
    //  - the backbone token comes from arcint's lgc::Sampler over
    //    llama_get_logits_ith(ctx_, -1) and n_vocab_, not common_sampler_sample;
    //  - only top_k/top_p/seed reach mtmd_helper_gen_audio_inp, as the reference
    //    passes them: a greedy backbone request does not make the codec/code-
    //    predictor sampling greedy, and top_k/top_p <= 0 make the helper fall
    //    back to mtmd_gen_inp_default rather than switch them off;
    //  - the helper's internal llama_process calls touch the shared context, so
    //    arcint holds its context mutex for the whole synthesis (the reference
    //    has the context to itself);
    //  - the logits reservation is lifted to n_batch under --tts, because an
    //    embedding context outputs every token of a batch.
    bool generate_speech(const SpeechInput& in, int slot, std::string& wav, std::string& error,
                         GenerationStats& stats) override {
        if (mctx_ == nullptr) { error = "the speech path needs --mmproj"; return false; }
        if (tts_info_.type == MTMD_GEN_AUDIO_TYPE_NONE) {
            error = "the loaded --mmproj carries no audio-generation half";
            return false;
        }
        const auto it = tts_profiles_.find(in.voice);
        if (it == tts_profiles_.end()) {
            error = log::format("voice '%s' is not enrolled on this server", in.voice.c_str());
            return false;
        }
        const TtsProfile& prof = it->second;
        const int         seq  = std::min(std::max(slot, 0), lanes_ - 1);
        const std::string lang = prof.language.empty() ? tts_lang_ : prof.language;

        // One seed for the backbone sampler and the codec pipeline, so a fixed
        // request seed makes the arm reproducible (milestone §8, the stochastic
        // risk). Unset: random, as the reference's LLAMA_DEFAULT_SEED.
        uint64_t sseed = in.sampler.seeded ? in.sampler.seed : 0;
        if (!in.sampler.seeded) {
            std::random_device rd;
            sseed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        }

        // A text whose tokens alone fill the lane cannot be synthesized: the
        // chat path's overflow, before anything runs (the helper exposes no
        // prompt size, so the template and the reference's few cells are
        // caught by the room check after the prompt, or fail in it).
        if (const int text_tok = static_cast<int>(tokenizer_->encode(in.text).size());
            cap_[static_cast<size_t>(seq)] > 0 && text_tok >= cap_[static_cast<size_t>(seq)])
            throw ContextOverflowError(text_tok, cap_[static_cast<size_t>(seq)]);

        // The helper's internal llama_process calls run on the shared context,
        // which is not thread-safe, and its embedding batches (output_all) read
        // the whole ubatch; the synthesis holds the context mutex, as the
        // reference has the context to itself.
        std::lock_guard<std::mutex> lk(mu_);
        // the lane is entered and left empty, whatever this call answers (the
        // helper's embedding positions are not the tokens slot_tokens_ records)
        LaneGuard lane{clear_lane(seq)};

        mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_file(
            mctx_, prof.reference_wav.c_str(), /*placeholder*/ false, mtmd_helper_init_opt_default());
        mtmd::bitmap_ptr speaker(wrap.bitmap);
        if (!speaker) {
            error = log::format("voice '%s': its reference recording could not be read",
                                prof.name.c_str());
            return false;
        }

        std::unique_ptr<mtmd_helper::gen_audio>& pipe = tts_gen_[static_cast<size_t>(seq)];
        if (!pipe) {
            // as tools/server/server-context.cpp (slot.tts.ctx.init, then the validity check)
            pipe = std::make_unique<mtmd_helper::gen_audio>();
            pipe->init(ctx_, mctx_);
            if (!pipe->valid()) {
                pipe.reset();
                error = "the context cannot run the audio generation of this model";
                return false;
            }
        }

        Sampler sampler(in.sampler, sseed);
        mtmd_helper_gen_audio_inp inp{};
        inp.seq_id      = seq;
        inp.prompt      = in.text.c_str();
        inp.prompt_len  = in.text.size();
        inp.speaker_ref = speaker.get();
        inp.lang        = lang.c_str();
        inp.top_k       = in.sampler.top_k;
        inp.top_p       = in.sampler.top_p;
        inp.seed        = in.sampler.seeded ? static_cast<uint32_t>(sseed) : UINT32_MAX;
        inp.out_type    = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
        if (pipe->set_input(&inp) != 0) {
            error = "the gen-audio pipeline refused the input (the reference, the language, or the "
                    "backbone's tokens)";
            return false;
        }

        std::vector<float> logits(n_vocab_);
        int32_t            ret = 1;
        while (ret > 0) {
            ret = pipe->step_prompt(n_batch_);
            if (ret < 0) { error = "prompt processing failed"; return false; }
        }
        copy_logits_locked(logits);
        int          sampled = sampler.sample(logits.data(), n_vocab_);
        sampler.observe(sampled);   // the reference accepts each sampled token
        const float* h       = llama_get_embeddings_ith(ctx_, -1);
        if (h == nullptr) {
            error = "llama.cpp returned no embeddings: the context lacks embeddings=1 (--tts)";
            return false;
        }

        // A frame is a backbone token: what the prompt and the reference left
        // of the lane bounds it, whatever the client asked (a request past it
        // would end in a decode failure). A text that leaves no room is the
        // client's overflow, refused as the chat path refuses it (DESIGN §3.8).
        const int lane_cap = cap_[static_cast<size_t>(seq)];
        const int used     = static_cast<int>(llama_memory_seq_pos_max(llama_get_memory(ctx_), seq)) + 1;
        const int asked    = in.sampler.max_tokens >= 0 ? in.sampler.max_tokens : 512;
        if (lane_cap > 0 && used + 1 >= lane_cap)
            throw ContextOverflowError(used, lane_cap);   // the guard clears on the way out
        const int    max_frames = lane_cap > 0 ? std::min(asked, lane_cap - used - 1) : asked;
        int          n_frames   = 0;
        bool         stop       = false;
        const float* h_next     = nullptr;
        const auto   t_gen      = clock_type::now();
        if (pipe->step_gen(sampled, h, &h_next, &stop) != 0) {
            error = "step_gen failed at the first frame";
            return false;
        }
        if (h_next != nullptr) {
            n_frames = 1;
            copy_logits_locked(logits);
        }
        // h_state passes through the helper's own buffer (stable across other
        // lanes), so only step_gen and the logits copy need the context.
        while (!stop && h_next != nullptr && n_frames < max_frames) {
            const float* state = h_next;
            h_next             = nullptr;
            sampled            = sampler.sample(logits.data(), n_vocab_);
            sampler.observe(sampled);
            if (pipe->step_gen(sampled, state, &h_next, &stop) != 0) {
                error = log::format("step_gen failed at frame %d", n_frames);
                return false;
            }
            if (h_next == nullptr) break;
            copy_logits_locked(logits);
            ++n_frames;
        }

        int32_t     rate   = 0;
        const char* data   = nullptr;
        size_t      len    = 0;
        int64_t     n_samp = 0;
        if (!stop && n_frames >= max_frames)
            log::warn(log::format("slot %d", slot), "speech stopped at %d frames (%s) before codec_eos: the audio "
                      "is cut", n_frames, max_frames < asked ? "the lane is full" : "max_tokens");
        if (pipe->get_output(&rate, &data, &len, &n_samp) != 0) { error = "get_output failed"; return false; }
        wav.assign(data, data + len);
        stats.completion_tokens = n_frames;
        stats.decode_seconds    = seconds_since(t_gen);
        return true;   // the lane is cleared on the way out (LaneGuard)
    }
#endif

    // One pooled vector per prompt (POST /v1/embeddings, POST /embeddings;
    // docs/embedding-service.md). The decode is the language path's own shape
    // -- one llama_process a micro-batch, the lane's sequence, positions from
    // zero -- with the two things an embedding needs: every token of the batch
    // is an output (llama-context.cpp refuses a pooled embedding otherwise),
    // and the context outputs embeddings. The flag for the latter is the
    // unit's, set once at the load; this call switches nothing.
    bool embed(const EmbeddingInput& in, int slot, std::vector<EmbeddingRow>& out,
               std::string& error, GenerationStats& stats) override {
        const int  seq    = std::min(std::max(slot, 0), lanes_ - 1);
        const int  cap    = cap_[static_cast<size_t>(seq)];
        const int  n_embd = llama_model_n_embd_out(model_);
        const auto t0     = clock_type::now();

        std::lock_guard<std::mutex> lk(mu_);
        // Nothing is switched per request here: the context already outputs
        // embeddings, set once at the load (the ctor). A per-request
        // llama_set_embeddings() would mark the scheduler for a re-reserve on
        // the way in and again on the way out, i.e. pay a graph and buffer
        // rebuild a request for a flag that never had to change.

        // The lane is left as the language path expects to find it, on EVERY
        // exit of this call: an embedding decode leaves the lane's cells at its
        // own positions while slot_tokens_ records nothing, and generate() trims
        // a lane only when its own token list is longer than the common prefix
        // (`if (common < have.size())`) -- with the token list empty nothing is
        // removed and the next prompt decodes at position 0 onto occupied
        // cells. The guard clears on entry, on the ordinary return, on every
        // `return false` below and on a throw (exec/lane_guard.h).
        LaneGuard lane{clear_lane(seq)};

        const llama_pooling_t pooling = llama_pooling_type(ctx_);
        const bool pooled = pooling != LLAMA_POOLING_TYPE_NONE;
        // A mean- or cls-pooled row is written per micro-batch
        // (llama-context.cpp's embd_seq), so an input longer than the
        // micro-batch would answer with the LAST chunk's pool alone. llama.cpp's
        // server warns about this at start (tools/server/server.cpp wants
        // n_ubatch >= n_batch for embeddings) and lets the vector be wrong;
        // arcint refuses and names the flag that lifts it. `last` pools the
        // sequence's last token, which the chunked decode gives exactly --
        // because the chunks are one prefill split over the lane's cells, and
        // that holds for a CAUSAL model only: a later chunk attends to the
        // earlier ones through the cells. A model with non-causal attention
        // reads each chunk alone (llama-context.cpp asserts n_ubatch >=
        // n_tokens for it), so its rows would be the rows of a chunk, not of
        // the input: not chunkable at all, refused below.
        const bool   causal    = llama_get_causal_attn(ctx_);
        const bool   chunkable = causal && (pooling == LLAMA_POOLING_TYPE_LAST || pooling == LLAMA_POOLING_TYPE_NONE);
        const size_t chunk     = static_cast<size_t>(std::max(1, n_ubatch_));

        out.clear();
        out.reserve(in.prompts.size());
        for (const std::vector<int>& ids : in.prompts) {
            // a lane is one sequence's state: the previous input's cells go, so
            // a vector never pools over a prefix this request was not given
            // (the guard covers the first input and the exits)
            lane.clear_now();

            if (cap > 0 && static_cast<int>(ids.size()) > cap)
                throw ContextOverflowError(static_cast<int>(ids.size()), cap);
            if (!chunkable && ids.size() > chunk) {
                // the client's input, not the server's fault: the handlers
                // answer an InputError with a 400 (run_embeddings)
                if (!causal)
                    throw InputError(log::format(
                        "an input of %zu tokens does not fit the %zu-token micro-batch of this "
                        "model, whose attention is not causal: a chunked decode attends to (and "
                        "pools) each chunk alone, so raise --prefill-chunk to at least %zu tokens "
                        "(under --embedding the micro-batch is the whole batch, and --prefill-ubatch "
                        "caps it)",
                        ids.size(), chunk, ids.size()));
                throw InputError(log::format(
                    "an input of %zu tokens does not fit the %zu-token micro-batch this %s-pooled "
                    "context needs it in: under --embedding the micro-batch is the whole batch, so "
                    "raise --prefill-chunk (2048 tokens unless it is given) and keep "
                    "--prefill-ubatch from cutting it -- or serve this model with --pooling last",
                    ids.size(), chunk, pooling_name(pooling)));
            }

            EmbeddingRow row;
            row.n_tokens = static_cast<int>(ids.size());
            for (size_t from = 0; from < ids.size(); from += chunk) {
                const size_t n = std::min(chunk, ids.size() - from);
                if (!decode_embd_locked(seq, ids.data() + from, n, from)) {
                    error = log::format("the embedding decode failed at token %zu of %zu", from,
                                        ids.size());
                    return false;
                }
                if (pooled) continue;
                // pooling none: one row a token, read off THIS call's outputs
                // before the next chunk overwrites them (llama_get_embeddings_ith
                // indexes the batch that was just processed)
                for (size_t i = 0; i < n; ++i) {
                    const float* e = llama_get_embeddings_ith(ctx_, static_cast<int32_t>(i));
                    if (e == nullptr) {
                        error = "llama.cpp returned no token embedding: the context is not outputting "
                                "embeddings";
                        return false;
                    }
                    row.vectors.emplace_back(e, e + n_embd);
                }
            }
            if (pooled) {
                const float* e = llama_get_embeddings_seq(ctx_, seq);
                if (e == nullptr) {
                    error = log::format(
                        "llama.cpp returned no pooled embedding for the sequence (pooling %s)",
                        pooling_name(pooling));
                    return false;
                }
                // llama.cpp's server normalises a pooled row and only a pooled
                // row (send_embedding): a per-token row of a pooling-none
                // context goes out as the model produced it
                row.vectors.push_back(embd_normalize(std::vector<float>(e, e + n_embd),
                                                     in.normalize));
            }
            stats.prompt_tokens += row.n_tokens;
            out.push_back(std::move(row));
        }
        stats.prefill_seconds = seconds_since(t0);
        return true;
    }

private:
    // One lane's state in one clear, for the paths that own a lane without being
    // the language path: its sequence's cells, the tokens the prefix cache
    // records for it, its checkpoints, and (with a drafter) the drafter's state
    // of that sequence. The caller holds mu_ for the scope it hands this to and
    // wraps it in a LaneGuard, so the clear runs on entry and on every exit
    // (exec/lane_guard.h); a lane whose cells are cleared while its token list
    // still names them is the opposite mistake, hence one place for both.
    struct LaneClear {
        LlamaBackend& self;
        int           seq;

        void operator()() const {
            llama_memory_seq_rm(llama_get_memory(self.ctx_), seq, -1, -1);
            self.slot_tokens_[static_cast<size_t>(seq)].clear();
            self.ckpts_[static_cast<size_t>(seq)].clear();
            if (self.spec_ != nullptr) {
                // the drafter's lane follows the target's: its carried hidden
                // row (MTP) or window K/V (DFlash2) belongs to a lane that
                // still holds the tokens it was written for
                self.spec_->seq_rm(seq, 0);
                self.spec_->reset(seq);
            }
        }
    };
    LaneClear clear_lane(int seq) { return LaneClear{*this, seq}; }

    // --llama-mtp: draft, verify [last, drafts...] in one target decode, keep
    // what the sampler agrees with. The sampler draws every verified position
    // in order, from the logits of the prefix it has itself accepted, so the
    // output is what the plain loop would sample (examples/speculative-simple
    // of the pinned llama.cpp, with arcint's sampler).
    FinishReason generate_spec(const GenerationInput& in, int slot, const TokenCallback& on_piece,
                               GenerationStats& stats) {
        const int seq = std::min(std::max(slot, 0), lanes_ - 1);
        try {
            return generate_spec_lane(in, seq, on_piece, stats);
        } catch (...) {
            // a failure between the target's decode and the bookkeeping would
            // leave the lane holding tokens `have` does not record: start over
            std::lock_guard<std::mutex> lk(mu_);
            slot_tokens_[static_cast<size_t>(seq)].clear();
            ckpts_[static_cast<size_t>(seq)].clear();
            spec_->seq_rm(seq, 0);
            spec_->reset(seq);
            throw;
        }
    }

    // The text that opens a user message after an assistant reply (ChatML:
    // the turn-start marker followed by the user role), from the template
    // by difference, as llama.cpp's autoparser finds its user_start: what
    // stands between a reply and the next user message, less what ends a
    // reply. Empty when the template renders neither.
    std::string user_start_text() const {
        static const char* u1 = "ARCINTPROBEUSERONE";
        static const char* a1 = "ARCINTPROBEREPLYONE";
        static const char* u2 = "ARCINTPROBEUSERTWO";
        try {
            minja::chat_template_options opts;
            opts.apply_polyfills = false;
            const json m_u1{{"role", "user"}, {"content", u1}}, m_a1{{"role", "assistant"}, {"content", a1}};
            minja::chat_template_inputs two, three;
            two.messages              = json::array({m_u1, m_a1});
            three.messages            = json::array({m_u1, m_a1, json{{"role", "user"}, {"content", u2}}});
            two.add_generation_prompt = three.add_generation_prompt = false;
            const std::string r2 = template_->apply(two, opts), r3 = template_->apply(three, opts);
            const size_t e2 = r2.rfind(a1), e3 = r3.find(a1), s3 = r3.rfind(u2);
            if (e2 == std::string::npos || e3 == std::string::npos || s3 == std::string::npos) return {};
            const std::string end = r2.substr(e2 + std::strlen(a1));
            std::string       mid = r3.substr(e3 + std::strlen(a1), s3 - e3 - std::strlen(a1));
            size_t k = 0;
            while (k < end.size() && k < mid.size() && end[k] == mid[k]) ++k;
            mid.erase(0, k);
            // trimmed, as llama.cpp's detect_user_start_marker: a trailing
            // newline or space would tokenize with the message's first
            // characters and miss it
            const auto ws = " \t\r\n";
            const size_t a = mid.find_first_not_of(ws), b = mid.find_last_not_of(ws);
            return a == std::string::npos ? std::string{} : mid.substr(a, b - a + 1);
        } catch (const std::exception&) {
            return {};
        }
    }

    // The expert cache's counters since the previous request: the share of
    // decode's routed experts served from a slot, and the swaps
    void log_expert_cache(int seq) {
#ifndef ARCINT_LLAMA_EXPERT_CACHE
        (void) seq;
    }
#else
        std::lock_guard<std::mutex> lk(mu_);   // the counters move inside llama_decode
        llama_expert_cache_info ec{};
        if (!llama_model_expert_cache_info(model_, &ec)) return;
        const uint64_t h = ec.decode_hits - ec_prev_.decode_hits, m = ec.decode_misses - ec_prev_.decode_misses;
        // The counters are the model's, not a sequence's: with more than one
        // lane they count every lane's decode since the previous line (any
        // lane's), so the line says so rather than passing for this request's
        // (snapshotting around each locked decode would put two counter reads
        // on every token's critical path for a log line)
        const char* scope = lanes_ > 1 ? " (process-wide, all lanes since the previous line)" : "";
        if (h + m > 0)
            log::info("slot", "lane %d: expert cache%s: %.1f %% of decode's routed experts on the card (%llu / %llu), %llu swaps in %llu adapts, %.2f s writing them",
                      seq, scope, 100.0 * static_cast<double>(h) / static_cast<double>(h + m), static_cast<unsigned long long>(h),
                      static_cast<unsigned long long>(h + m), static_cast<unsigned long long>(ec.swaps - ec_prev_.swaps),
                      static_cast<unsigned long long>(ec.adapts - ec_prev_.adapts),
                      static_cast<double>(ec.apply_us - ec_prev_.apply_us) / 1e6);
        ec_prev_ = ec;
#ifdef ARCINT_LLAMA_EXPERT_CACHE_DEV
        // under the layer split, each card's share too (the line above sums them)
        const int n_ec = llama_model_expert_cache_count(model_);
        for (int i = 0; n_ec > 1 && i < n_ec && i < static_cast<int>(ec_prev_dev_.size()); ++i) {
            llama_expert_cache_info ei{};
            if (!llama_model_expert_cache_info_dev(model_, i, &ei)) continue;
            llama_expert_cache_info& p = ec_prev_dev_[static_cast<size_t>(i)];
            const uint64_t hi = ei.decode_hits - p.decode_hits, mi = ei.decode_misses - p.decode_misses;
            const char*    dn = card_desc(llama_model_expert_cache_device(model_, i));
            // every card, also one that counted nothing (its ids not read)
            {
                log::info("slot", "lane %d: expert cache %s%s: %.1f %% of decode's routed experts on the card (%llu / %llu), %llu swaps",
                          seq, dn ? dn : "?", lanes_ > 1 ? " (process-wide)" : "", hi + mi > 0 ? 100.0 * static_cast<double>(hi) / static_cast<double>(hi + mi) : 0.0,
                          static_cast<unsigned long long>(hi), static_cast<unsigned long long>(hi + mi),
                          static_cast<unsigned long long>(ei.swaps - p.swaps));
            }
            p = ei;
        }
#endif
    }
#endif

    // The prompt's ids. A vocabulary that wants BOS (Mistral's Tekken) gets it
    // when the rendered template did not write it: encode() adds no special
    // tokens, so a finetune's template without {{ bos_token }} would otherwise
    // run without BOS
    std::vector<int> prompt_tokens(const GenerationInput& in) const {
        std::vector<int> ids = prompt_ids_raw(in, *tokenizer_);
        const llama_token bos = llama_vocab_bos(vocab_);
        if (in.prompt_ids.empty() && llama_vocab_get_add_bos(vocab_) && bos != LLAMA_TOKEN_NULL &&
            (ids.empty() || ids.front() != bos))
            ids.insert(ids.begin(), bos);
        return ids;
    }

    FinishReason generate_spec_lane(const GenerationInput& in, int seq, const TokenCallback& on_piece,
                                    GenerationStats& stats) {
        const int              cap    = cap_[static_cast<size_t>(seq)];   // the lane's context
        const std::vector<int> prompt = prompt_tokens(in);
        stats.prompt_tokens = static_cast<int>(prompt.size());
        if (dory_turn_) stats.dory_loops = dory_run_loops(in.dory_loops, status_.dory.loops);
        if (prompt.empty()) return FinishReason::Stop;
        if (static_cast<int>(prompt.size()) >= cap) {
            log::warn("slot", "lane %d: prompt of %zu tokens does not fit n_ctx %d", seq, prompt.size(), cap);
            return FinishReason::Length;
        }
        uint64_t seed = in.sampler.seed;
        if (!in.sampler.seeded) {
            std::random_device rd;
            seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        }
        Sampler sampler(in.sampler, seed);
        sampler.set_prompt(prompt);
        prepare_think_ctx(in.sampler, cap, stats.prompt_tokens, sampler);
        prepare_think_mask(in, sampler);
        prepare_loop_guard(in, sampler);
        const auto tool_grammar = prepare_tool_grammar(in, prompt, sampler);
        // the verify logits top-k on the device: a clean sampler on one speculative lane, k pairs a row.
        // The gate is the request's, not the drafter's: 0588's graph op (the target verify's rows) and
        // walk_verify_k are backend- and drafter-neutral, so the dflash_ conjunct 71b49586 shipped it
        // with was policy, not a limit - MTP verifies take the same path (TQ #516). DFlash2, DSpark and
        // EAGLE-3 v2 already passed it (they all set dflash_); this widens it to MTP.
        bool use_topk = false;
        int  topk_k   = 0;
        const bool topk_on    = spec_topk_on();
        const bool topk_check = spec_topk_check();
        std::string topk_reason = "env off";
        if (topk_on && spec_) {
            if (lanes_ != 1) topk_reason = "multi-lane";
            else if (!sampler.topk_request_eligible()) topk_reason = "sampler not eligible";
            else { use_topk = true; topk_k = sampler.topk_request_k(); topk_reason = "on"; }
        }
        if (spec_) {
            llama_set_logits_topk(ctx_, use_topk ? topk_k : 0);
            llama_set_logits_topk_check(ctx_, use_topk && topk_check);
        }
        // ARCINT_VERIFY_WALK_DEV: a greedy verify round's decision from the device (default-ON since
        // TQ #516's B60 card row; an explicit 0 keeps the full rows). A round asks for it only for one lane, no top-k pairs this round
        // and a real verify (n > 1); the sampler's own hint rule is the per-round eligibility, asked
        // when the step is posted. The device's answer is one compact read a round; the rows stay on
        // the card, and a round the device does not answer reads them and says so once.
        const bool vwalk_on  = verify_walk_dev_on();
        bool       use_vwalk = false;
        if (vwalk_on && !use_topk && lanes_ == 1) use_vwalk = true;
        std::vector<int>&  have = slot_tokens_[static_cast<size_t>(seq)];
        std::vector<float> rows;   // the verified rows' logits

        // arcint.priority == "background": preserve the lane's interactive KV
        // state, token list, and checkpoints across this background turn.
        PreserveKvGuard preserve_kv(*this, seq, in.preserve_kv);

        // ------------------------------------------------------------ prefill
        // All but the last prompt token: the loop below starts from it.
        const auto   t_prefill = clock_type::now();
        const size_t n_pre     = prompt.size() - 1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            preserve_kv.capture_locked();
            if (!in.preserve_kv && in.cache_prompt && in.restore_kv_state &&
                !in.restore_kv_state->empty() && !in.restore_kv_tokens.empty()) {
                const size_t cur_common = kv_prefix_common(have, prompt, n_pre, true);
                if (cur_common < in.restore_kv_tokens.size()) {
                    if (restore_slot_state_locked(seq, in.restore_kv_tokens, *in.restore_kv_state) &&
                        spec_) {
                        spec_->seq_rm(seq, 0);
                    }
                }
            }
#ifdef ARCINT_LLAMA_SLOT_LOAN
            // as generate(): a loan left out refuses the request, read under mu_
            if (!slot_loan::request_start_ok(llama_context_slot_loan_out(ctx_)))
                throw std::runtime_error(log::format("the slot loan's state is %s; refusing this request (a lent slot must never be read as an expert)",
                                                     llama_context_slot_loan_state(ctx_) ? llama_context_slot_loan_state(ctx_) : "unusable"));
#endif
            dory_prepare_locked(seq, in, have, stats);
            if (stats.dory_reprefill) spec_->reset(seq);
            size_t common = kv_prefix_common(have, prompt, n_pre, in.cache_prompt);
            // ARCINT_MTP_CAPTURE (exec/mtp_capture.h): every prompt token must decode, or its rows
            // are missing from the capture; the lane starts empty (the same cut a diverging prompt takes)
            if (mtp_capture_on()) common = 0;
            if (common < have.size()) {
                // where the target's recurrent state cannot step back to the
                // cut, it resumes from its newest checkpoint inside the prefix
                // (llama.cpp leaves the memory untouched when it refuses);
                // without one, or if the drafter's cut is refused, the lane
                // clears. The drafter keeps what stands below the cut.
                // --llama-swa-window: the same window rule as generate()'s;
                // the target's trim rides spec_->seq_rm below
                const bool swa_ok = !(swa_window_ && n_swa_ > 0) ||
                                    swa_window_trim_complete(n_swa_, llama_memory_attn_seq_pos_min(llama_get_memory(ctx_), seq), common);
                const Checkpoint* c = nullptr;
                const size_t      prefix = common;
                bool              target_refused = false;
                if (!swa_ok || !llama_memory_seq_rm(llama_get_memory(ctx_), seq, static_cast<llama_pos>(common), -1)) {
                    target_refused = true;
                    c      = in.cache_prompt ? restore_ckpt_locked(seq, common) : nullptr;
                    common = c != nullptr ? c->n_tokens : 0;
                    if (state_trace_on())
                        st_ckpt(0, seq, target_refused ? "restore" : "trim", common,
                                c ? static_cast<int>(c->n_tokens) : -1, c ? state_trace_sum(c->dft_state.data(), c->dft_state.size()) : 0,
                                c ? "ckpt" : "none");
                }
                const bool spec_refused = !spec_->seq_rm(seq, common);
                if (state_trace_on())
                    st_seq_rm(0, seq, "spec", static_cast<long long>(common), -1LL, !spec_refused, target_refused ? "target_refused" : "trim");
                if (spec_refused) common = 0;
                else if (c != nullptr) spec_->set_carried_state(seq, common, c->dft_state);
                if (target_refused || spec_refused) {
                    const PrefixCheckpoint ck = spec_refused || c == nullptr ? PrefixCheckpoint::none
                                                                               : PrefixCheckpoint::restored;
                    log::warn("slot", "%s", prefix_reuse_refused_line(seq, have.size(), prefix, swa_ok, spec_refused && !target_refused,
                                                                      ck, common, n_pre + 1, common).c_str());
                }
            }
            drop_ckpts_after_locked(seq, common);
            have.resize(common);
            stats.cache_hit_tokens = static_cast<int>(common);
            if (!prefill_with_loan_locked(prompt, common, n_pre, have, [&](const std::vector<int>& p, size_t f, size_t e, std::vector<int>& h) {
                    return prefill_locked(seq, p, f, e, h, [&](const int* t, size_t n, size_t at) {
                        return spec_->decode(t, n, at, seq, false) == 0;
                    }, in);
                })) {
                stats.prompt_tokens_prefilled = prefilled_so_far(have, common);
                stats.abort_cause            = abort_cause_of(in);
                stats.prefill_seconds        = seconds_since(t_prefill);
                return FinishReason::Abort;
            }
        }
        stats.prefill_seconds = seconds_since(t_prefill);
        // the drafter's failed checkpoint restores, cumulative (the decode line shows them when non-zero)
        {
            std::lock_guard<std::mutex> lk(mu_);   // the counters change under mu_ (set_carried_state)
            stats.dflash_lane_failures = spec_->state_failures();
        }

        // ------------------------------------------------------------- decode
        const auto   t_decode = clock_type::now();
        // ARCINT_MTP_TRACE's request counter (exec/mtp_trace.h): a per-request
        // id in the line, not the lane's index, so the replay can split one
        // process's history per request
        const unsigned long long req_id = ++mtp_req_;
        FinishReason reason   = FinishReason::Stop;
        int          id_last  = prompt.back();
        std::vector<int> batch;
        // a lane in this loop: another lane's step waits a moment for its step
        struct Decoding {
            LlamaBackend& b;
            int           seq;
            Decoding(LlamaBackend& be, int s) : b(be), seq(s) { b.set_decoding(seq, true); }
            ~Decoding() { b.set_decoding(seq, false); }
        };
        std::optional<Decoding> decoding(std::in_place, *this, seq);
        clock_type::time_point last_peer = t_decode - std::chrono::seconds(1);   // first check at once
        // ARCINT_MTP_TRACE (exec/mtp_trace.h): one record buffered one round, so
        // each line carries its OWN round's duration - its start to the next
        // round's start, the last round's to the loop's exit. The previous
        // format carried round k-1's duration on round k's rows.
        std::optional<MtpTraceRound> pending_trace;
        clock_type::time_point       prev_trace_start = t_decode;
        SpecWatchdog wd;
        while (true) {
            // A stop signal or a gone client at the token boundary, as the
            // plain loop (DESIGN §3.7).
            if (stop_requested(in) || peer_gone(in, last_peer)) {
                stats.abort_cause = abort_cause_of(in);
                reason            = FinishReason::Abort;
                break;
            }
            // the round's head (exec/spec_depth.h): Length at the lane's
            // context, else the tokens that may still be emitted, the plain
            // loop's max_tokens and context checks; the verify of 1 + n_max
            // then ends below the lane's cap, so a lane's cells never reach
            // into the other lanes' share of the pool
            const SpecRoundHead head = spec_round_head(cap, have.size(), in.sampler.max_tokens, stats.completion_tokens);
            if (head.length) {
                reason = FinishReason::Length;
                break;
            }
            const int budget = head.budget;
            // the round's own bookkeeping: its start, the depth it starts at, and
            // the start-to-start time the trace records (the doc's open question)
            const size_t pos0 = have.size();
            // --llama-mtp-depth-max: the round's depth is the slot's tokens plus
            // id_last, which stands in the context next; past the cutoff the
            // width is 0 and the round is a one-row decode, no draft proposed.
            // The depth is read here every round, so a later shorter request on
            // the slot drafts again.
            const int n_max = wd.drafting_off ? 0 : spec_width(n_draft_, budget, mtp_depth_max_, pos0 + 1);
            std::vector<int> draft;
            std::vector<float> probs;   // exec/mtp_trace.h: filled by draft_multi when the trace is on
            const auto   t_start = clock_type::now();
            if (pending_trace) {
                // the previous round ran from prev_trace_start to this start
                pending_trace->round_ms =
                    std::chrono::duration<double, std::milli>(t_start - prev_trace_start).count();
                mtp_trace_write(*pending_trace);
                pending_trace.reset();
            }
            prev_trace_start = t_start;
            double t_propose_s = 0.0, t_verify_s = 0.0;   // the round's halves, out of the step's block
            // the device's candidate pairs, out of the step's block: the walk reads them after the lock
            std::vector<float>   pair_vals;
            std::vector<int32_t> pair_ids;
            int                  pair_k = 0;
            // the device verify walk's ids, out of the step's block: the walk reads them after the lock
            bool                 vwalk_ids = false;
            std::vector<int32_t> walk_ids;
            {
                // the step, with the other lanes' steps that are ready: one draft
                // step for all, then one target decode for all the verifies
                // (llama.cpp's server drafts and batches its slots the same way);
                // the rows leave the context under the lock, before another
                // decode overwrites them
                StepReq req;
                req.seq     = seq;
                req.id_last = id_last;
                req.pos     = have.size();
                req.n_max   = n_max;
                req.draft   = &draft;
                req.batch   = &batch;
                req.rows    = &rows;
                req.probs   = &probs;
                req.topk    = use_topk && n_max > 0;   // a one-row verify has no top-k graph result
                req.topk_k  = topk_k;
                req.vwalk   = use_vwalk && n_max > 0 && sampler.hint_eligible();   // a one-row verify is a plain decode
                if (step_combined(req) != 0) throw std::runtime_error("llama_decode failed during verify");
                stats.draft_propose_seconds += req.t_propose;
                stats.draft_verify_seconds += req.t_verify;
                t_propose_s = req.t_propose;
                t_verify_s  = req.t_verify;
                if (req.topk) {
                    pair_k   = req.topk_k;
                    pair_vals = std::move(req.kval);
                    pair_ids  = std::move(req.kids);
                }
                // the round's decision and its rows: step_combined copies every row of the verify batch to
                // the host (the walk reads them all), one batch of 1 + the drafts a lane. The card's argmax
                // answers one row only, so a verify round is not a fast-path candidate here (ARCINT_GREEDY_DEVICE).
                // The device verify walk (ARCINT_VERIFY_WALK_DEV) answers the round with the ids and the
                // decision instead: one compact read, the rows stay on the card, and the decode line counts
                // that one read as one row's worth - never less than what was read.
                ++stats.logits_steps;
                if (req.vwalk && !req.vneeds_host && rows.empty()) {
                    ++stats.logits_rows_pulled;
                } else {
                    stats.logits_rows_pulled += static_cast<int>(rows.size() / static_cast<size_t>(n_vocab_));
                }
                if (req.vwalk && !req.vneeds_host) {
                    vwalk_ids = true;
                    walk_ids  = req.vids;
                }
            }
            stats.draft_proposed += static_cast<int>(draft.size());
            ++stats.draft_steps;
#if ARCINT_DFLASH_RED == 7
            // red case (DFlash2's lossless check): every draft token accepted
            // whatever the target's rows say -- the answers must suffer. It writes the rows: a round
            // whose rows never left the card (the device verify walk) has none to write.
            if (rows.empty()) throw std::runtime_error("ARCINT_DFLASH_RED=7 needs the full rows: run it with ARCINT_VERIFY_WALK_DEV=0");
            for (size_t i = 0; i < draft.size(); ++i) rows[i * n_vocab_ + static_cast<size_t>(draft[i])] = 1e30f;
#endif
            double     emit_s = 0.0;
            // llava: the verify walk samples each row with the sampler state as
            // of that token -- sample(), then emit (which decodes and hands on
            // the piece), then walk_verify's own observe(token, piece), the
            // token's one observation, before the next row. So a
            // closer inside the verified span switches the following draws to
            // the answer row exactly as it would in the plain loop; observe()
            // counts the closer as the answer history's edge (not into it) and
            // every token after it into the answer's own presence counts, so a
            // verify that closes mid-span starts the history at the right token.
            //
            // loop-guard door under speculation: its mask is applied inside
            // sample(), so each verified row is drawn from the masked row just
            // as the plain loop's would be. A draft token the door forbids is
            // not the drawn token, so the walk breaks on that mismatch and the
            // remaining drafts are dropped; no drafter state is advanced past
            // the boundary (spec_->accept gets the walked acceptance only).
            //
            // loop-guard under speculation: sample() returns a forced token
            // (the nudge's next id, or the closer id for a slap) at the row
            // boundary it is drawn for. The walk emits and observes it; when it
            // differs from the draft at that position the walk breaks on the
            // draft mismatch, so the remaining drafts in flight are dropped and
            // the accept below keeps only the emitted prefix. A nudge therefore
            // costs one decode step per sentence token under draft-rich decode
            // (the drafts are re-proposed next step), which is the simple,
            // correct rule; a slap costs one step and closes the block. No
            // drafter state is advanced past the boundary because spec_->accept
            // is called with the walked acceptance only.
            // the watchdog's regime: a stochastic target draw makes an all-rejected verify
            // a normal near-flat-row streak, not evidence of a misaligned drafter
            {
                const Sampler::EffectiveRow wr = sampler.effective_row();
                wd.stochastic = wr.temperature > 0.0f && wr.top_k != 1;
            }
            const auto walk_is_stop = [&](int tok) { return is_stop(in.sampler, tok); };
            const auto walk_emit = [&](int tok, std::string& piece) {
                const auto t_emit = clock_type::now();
                piece             = tokenizer_->decode_one(tok);
                const Control ctl = on_piece(piece, tok);
                emit_s += seconds_since(t_emit);
                return ctl;   // the walk observes (tok, piece) once
            };
            const auto t_walk = clock_type::now();
            // the device verify walk's fallback row: the reduction answered, but a row's hint was not
            // taken (the think mask killed the argmax, or the request stopped being hint-eligible):
            // read the rows once and draw them the plain way from there on
            bool       rows_read = !rows.empty();
            const auto rows_at   = [&](size_t i) -> float* {
                if (!rows_read) {
                    std::lock_guard<std::mutex> lk(mu_);
                    // fill the host buffer from the card, then read the rows the way the row path
                    // reads them (get_logits_ith's row index, as copy_rows uses it)
                    if (llama_get_logits_late(ctx_) == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                    rows.resize(batch.size() * n_vocab_);
                    for (size_t j = 0; j < batch.size(); ++j) {
                        const float* l = llama_get_logits_ith(ctx_, static_cast<int32_t>(j));
                        if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
                        std::copy(l, l + n_vocab_, rows.begin() + static_cast<long>(j * n_vocab_));
                    }
                    rows_read = true;
                    ++verify_walk_row_reads_;
                    stats.logits_rows_pulled += static_cast<int>(batch.size());
                }
                return rows.data() + i * static_cast<size_t>(n_vocab_);
            };
            const VerifyWalk w = pair_k > 0
                ? walk_verify_k(pair_vals.data(), pair_ids.data(), batch.size(), static_cast<size_t>(pair_k),
                                n_vocab_, draft, sampler, budget, walk_is_stop, walk_emit)
                : (vwalk_ids
                       ? walk_verify_dev(walk_ids.data(), batch.size(), n_vocab_, draft, sampler, budget,
                                         walk_is_stop, walk_emit, rows_at)
                       : walk_verify(rows.data(), batch.size(), n_vocab_, draft, sampler, budget, walk_is_stop, walk_emit));
            stats.decode_emit_seconds += emit_s;
            stats.decode_sample_seconds += seconds_since(t_walk) - emit_s;
            stats.completion_tokens += w.emitted;
            stats.draft_accepted += w.accepted;
            // -vv: a line a verify, to set a run's acceptance beside another
            // engine's step by step (llama-server's trace: accepted a/n)
            if (log::enabled(log::Level::Debug))
                log::debug("spec", "lane %d: verify at %zu: accepted %d/%zu, emitted %d", seq, have.size(), w.accepted,
                           draft.size(), w.emitted);
            if (state_trace_on()) {
                llama_context* dc = spec_->draft_context();
                const llama_pos dft_max = dc ? llama_memory_seq_pos_max(llama_get_memory(dc), seq) : -1;
                st_verify(0, seq, stats.draft_steps, static_cast<int>(draft.size()), w.accepted,
                          static_cast<long long>(have.size()), static_cast<long long>(have.size() + w.emitted),
                          static_cast<long long>(dft_max), 0);
            }
            spec_round_commit(have, id_last, draft, w);   // exec/verify_walk.h
            const auto t_r = clock_type::now();
            {
                std::lock_guard<std::mutex> lk(mu_);
                spec_->accept(seq, w.accepted);
                // at most n_draft positions back: within the target's snapshots
                if (!spec_->seq_rm(seq, have.size()))
                    throw std::runtime_error("llama.cpp refused the draft rollback");
            }
            stats.draft_rollback_seconds += seconds_since(t_r);
            // --llama-mtp-policy cost: the round's outcome to the rule (section
            // 5.2): the verified window's drafts and probabilities, the walk's
            // accepted count, and the round's own time - its start to here,
            // which is propose + verify + walk + rollback. The trace's
            // start-to-start measured that gap at 0.6 % (7.6); the last round
            // has no next start, so this is the only measure it can have.
            if (spec_->mtp_policy_on()) {
                const double round_ms = std::chrono::duration<double, std::milli>(clock_type::now() - t_start).count();
                std::lock_guard<std::mutex> lk(mu_);
                spec_->mtp_observe(seq, probs, static_cast<int>(draft.size()), w.accepted,
                                   static_cast<int>(batch.size()), round_ms, pos0);
            }
            // one trace record a verify round, off by default (exec/mtp_trace.h):
            // buffered, because its duration is known only at the next round's
            // start; the replay needs the per-width round time and the chain's
            // own probabilities, and a draft never made is absent from `p`.
            // every drafting arm, a DFlash drafter's included: the record is what
            // a reading of the pipeline's rounds is made of (exec/mtp_trace.h)
            if (mtp_trace_round_recorded(mtp_trace_on(), dflash_)) {
                MtpTraceRound tr;
                tr.req             = req_id;
                tr.seq             = seq;
                tr.pos             = static_cast<long long>(pos0);
                tr.rows            = static_cast<int>(batch.size());
                tr.accepted        = w.accepted;
                tr.nmax            = n_max;
                tr.min_p           = mtp_min_p_;
                tr.probs           = probs;
                tr.t_propose_ms    = t_propose_s * 1000.0;
                tr.t_verify_ms     = t_verify_s * 1000.0;
                pending_trace      = std::move(tr);
            }
            if (wd.observe(static_cast<int>(draft.size()), w.accepted, wd.stochastic)) {
                log::warn("spec", "lane %d: watchdog: %d consecutive verifies with 0 accepted "
                          "(%d proposed, %s, reset %d/3)",
                          seq, wd.last_rounds, wd.last_proposed, wd.stochastic ? "stochastic draw" : "greedy draw",
                          wd.resets);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    spec_->reset(seq);
                }
                if (wd.fired_off) {
                    log::warn("spec", "lane %d: watchdog: %d resets with no recovery; "
                              "disabling drafting for the rest of this request",
                              seq, wd.resets);
                }
            }
            if (w.done) {
                reason = w.reason;
                break;
            }
        }
        if (pending_trace) {
            // the request's last round: no next start, so start to the loop's exit
            pending_trace->round_ms =
                std::chrono::duration<double, std::milli>(clock_type::now() - prev_trace_start).count();
            mtp_trace_write(*pending_trace);
        }
        decoding.reset();   // this lane posts no more steps
        stats.decode_seconds = seconds_since(t_decode);
        if (lanes_ > 1) {
            std::lock_guard<std::mutex> lk(mu_);
            log::info("slot", "lane %d: %llu steps so far shared with another lane's, %llu of them with verifies of "
                              "different lengths (process-wide)", seq,
                      static_cast<unsigned long long>(n_combined_), static_cast<unsigned long long>(n_uneven_));
        }
        report_tool_grammar(seq, tool_grammar.get(), sampler, stats);
        report_loop_guard(seq, sampler, stats);
        {
            uint64_t cr = 0, cm = 0;
            spec_->feature_check_report(&cr, &cm);
            if (cr > 0 || cm > 0)
                log::warn("dflash", "lane %d: feature device CHECK: %llu rows compared against the host extraction, "
                          "%llu mismatches (tolerance 0)", seq,
                          static_cast<unsigned long long>(cr), static_cast<unsigned long long>(cm));
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t cr = verify_topk_rows_, cd = verify_topk_diffs_, ct = verify_topk_ties_, fr = verify_full_rows_,
                           tr = verify_topk_rounds_;
            verify_topk_rows_ = verify_topk_diffs_ = verify_topk_ties_ = verify_full_rows_ = verify_topk_rounds_ = 0;
            if (cr > 0)
                log::warn("spec", "lane %d: verify top-k CHECK: %llu rows compared against the host top-k, "
                          "%llu differences (tolerance 0), %llu rows with a tie at the cut", seq,
                          static_cast<unsigned long long>(cr), static_cast<unsigned long long>(cd),
                          static_cast<unsigned long long>(ct));
            // the lever's fires count: printed for every request it is armed for that ran a verify (a
            // draft was proposed and verified), whatever the counts. A measurement that served 0 rounds
            // is invalid on its face, so the line says so in the 0-fires case it exists to expose,
            // instead of staying silent in exactly that case.
            if (topk_on && stats.draft_proposed > 0)
                log::warn("spec", "lane %d: verify top-k: %llu rounds served by the device's k pairs, "
                          "%llu rows fell back to the full rows (top-k off: %s)", seq,
                          static_cast<unsigned long long>(tr), static_cast<unsigned long long>(fr), topk_reason.c_str());
        }
        if (vwalk_on) {
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t vr = verify_walk_rows_, vd = verify_walk_diffs_, vf = verify_walk_fallbacks_,
                           vrr = verify_walk_row_reads_;
            verify_walk_rows_ = verify_walk_diffs_ = verify_walk_fallbacks_ = verify_walk_row_reads_ = 0;
            // printed for every request the lever is armed for that ran a verify, whatever the counts:
            // 0 rounds answered on the card is the measurement the rule invalidates, and the line says so
            if (stats.draft_proposed > 0)
                log::warn("spec", "lane %d: verify walk on the device: %llu rounds answered on the card, "
                                  "%llu needed the rows mid-walk, %llu fell back to the full rows, "
                                  "%llu differences in the CHECK arm (tolerance 0)",
                          seq, static_cast<unsigned long long>(vr), static_cast<unsigned long long>(vrr),
                          static_cast<unsigned long long>(vf), static_cast<unsigned long long>(vd));
        }
        log_expert_cache(seq);
        // 0129p: the request's end (a served request is not ended by seq_rm: the cache keeps
        // the prefix for reuse, so the stream's counts need this call). One line per request.
        llama_memory_request_end(llama_get_memory(ctx_));
        return reason;
    }

    // Prompt tokens [from, to) of `seq` in batches, appended to `have`, with
    // checkpoints where llama.cpp's server makes them
    // (tools/server/server-context.cpp at the pin): at the start of a batch
    // that begins the last user message, a user message more than
    // --llama-checkpoint-step tokens past the lane's newest checkpoint, or
    // 4 + n_ubatch and 4 tokens before the prompt's end, the batches broken
    // there. A follow-up whose template re-renders the reply (the generation
    // prompt's think block dropped) shares the prompt up to a few tokens
    // before its end; an edited message, up to that message's start. Caller
    // holds mu_.
    template <class Decode>
    bool prefill_locked(int seq, const std::vector<int>& prompt, size_t from, size_t to, std::vector<int>& have,
                        Decode&& decode, const GenerationInput& in) {
        const bool   ckpt = ckpt_on_;
        const size_t P    = prompt.size();
        const size_t nub  = static_cast<size_t>(n_ubatch_);
        ++ckpt_req_;
        std::vector<size_t> users;   // the user messages' first tokens
        if (ckpt && !user_start_.empty())
            for (size_t i = 0; i + user_start_.size() <= P; ++i)
                if (std::equal(user_start_.begin(), user_start_.end(), prompt.begin() + static_cast<long>(i)))
                    users.push_back(i);
        const size_t last_user = users.empty() ? SIZE_MAX : users.back();
        std::vector<size_t> ends;    // 4 + n_ubatch and 4 before the end (llama.cpp's checkpoint_offsets)
        for (size_t off : {4 + nub, size_t{4}}) {
            const size_t n_last = std::min(static_cast<size_t>(n_batch_), off);
            if (P > n_last) ends.push_back(P - n_last);
        }
        const auto& list   = ckpts_[static_cast<size_t>(seq)];
        auto newest        = [&] { return list.empty() ? size_t{0} : list.back().n_tokens; };
        auto is_user       = [&](size_t at) { return std::binary_search(users.begin(), users.end(), at); };
        // where a batch stops early: a user start the checkpoint rule takes,
        // or an end offset; `empty` and `newest_n` are the lane's checkpoints
        auto breaks_at     = [&](size_t at, bool empty, size_t newest_n) {
            if (!ckpt) return false;
            if (is_user(at) && (at == last_user || empty || at > newest_n + ckpt_step_)) return true;
            return std::find(ends.begin(), ends.end(), at) != ends.end();
        };
        // the batch from `at` (its end in `e`) and whether a checkpoint is
        // taken at its start, given the lane's checkpoints
        auto step          = [&](size_t at, bool empty, size_t newest_n, size_t& e) {
            e = std::min(to, at + static_cast<size_t>(n_batch_));
            for (size_t i = at + 1; i < e; ++i)
                if (breaks_at(i, empty, newest_n)) {
                    e = i;
                    break;
                }
            if (!ckpt || at == 0) return false;
            // llama.cpp: a mid-prompt batch only when it starts a user
            // message or ends within a ubatch of the prompt's end; then not
            // within the step of the newest, unless it is the last user
            // message or near the end
            const bool near_end = P < e + nub;
            const bool last_one = e == to;
            const bool take     = last_one || is_user(at) || near_end;
            return take && (empty || at == last_user || near_end || at > newest_n + ckpt_step_);
        };
        if (spec_) {
            // the drafter may leave out prompt rows (DFlash2: those its
            // window never reaches), but not the rows before a checkpoint
            // this prefill takes: its state is what a restore reads back.
            // The checkpoints from a dry run of the same rules (a save makes
            // its position the lane's newest)
            std::vector<size_t> keep;
            bool                empty    = list.empty();
            size_t              newest_n = newest();
            for (size_t at = from; at < to;) {
                size_t e = at;
                if (step(at, empty, newest_n, e)) {
                    keep.push_back(at);
                    empty    = false;
                    newest_n = at;
                }
                at = e;
            }
            spec_->prefill_plan(seq, to, keep);
        }
        for (size_t at = from; at < to;) {
            // A stop signal or a gone client at every ubatch boundary: without
            // this a long prompt's prefill, which writes nothing, holds the
            // lane for its whole remaining run after the client has left.
            if (stop_requested(in) || (in.peer_alive && !in.peer_alive())) return false;
            size_t e = at;
            if (step(at, list.empty(), newest(), e) && !in.preserve_kv) save_ckpt_locked(seq, at);
            const FtracePhase ftp(GGML_FTRACE_PHASE_PREFILL);
            if (!decode(prompt.data() + at, e - at, at))
                throw std::runtime_error("llama_decode failed during prefill");
            have.insert(have.end(), prompt.begin() + static_cast<long>(at), prompt.begin() + static_cast<long>(e));
            at = e;
        }
        return true;
    }

    // A checkpoint of what `seq` holds after n_tokens tokens: only the part of
    // the memory llama.cpp cannot roll back (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY:
    // a hybrid model's recurrent state, and the SWA window when --llama-swa-window
    // sizes the cache to it), in host memory, with the drafter's carried row.
    // At most --llama-checkpoints; when full, llama.cpp's eviction: first the
    // ones within the step of an earlier one that an earlier request made, then
    // the oldest. One already at n_tokens is kept (the lane's tokens below it
    // are unchanged, so is its state). Caller holds mu_.
    void save_ckpt_locked(int seq, size_t n_tokens) {
        if (ckpt_stale_) return;   // never restorable without the view-write path (core/swa_window.h)
        auto& list = ckpts_[static_cast<size_t>(seq)];
        while (!list.empty() && list.back().n_tokens > n_tokens) list.pop_back();
        if (!list.empty() && list.back().n_tokens == n_tokens) {
            list.back().req = ckpt_req_;   // as llama.cpp's supersede: the current request's now
            return;
        }
        Checkpoint c;
        c.n_tokens = n_tokens;
        c.req      = ckpt_req_;
        const size_t size = llama_state_seq_get_size_ext(ctx_, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (size == 0) return;
        c.state.resize(size);
        if (llama_state_seq_get_data_ext(ctx_, c.state.data(), size, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size) {
            log::warn("slot", "lane %d: checkpoint at %zu tokens failed", seq, n_tokens);
            return;
        }
        // --llama-swa-window: a lane's partial state must hold cells (its SWA
        // window and, on a hybrid, the recurrent cell); the empty-lane baseline
        // is headers only, so a state that does not exceed it carries nothing a
        // restore could resume from. A hybrid's recurrent cell alone would pass
        // this; that the SWA part is really in the blob is what
        // tools/swa_ckpt_probe.cpp and the load's size line verify
        if (swa_window_ && n_swa_ > 0 && ckpt_empty_bytes_ > 0 && n_tokens > 0 && size <= ckpt_empty_bytes_) {
            if (!ckpt_no_swa_warned_) {
                ckpt_no_swa_warned_ = true;
                log::warn("slot", "lane %d: checkpoint at %zu tokens (%zu bytes) does not exceed the empty state's %zu bytes: it carries no cache state; dropping such checkpoints",
                          seq, n_tokens, size, ckpt_empty_bytes_);
            }
            return;
        }
        if (spec_) c.dft_state = spec_->carried_state(seq, n_tokens);
        size_t last = SIZE_MAX;   // the condition re-checked each step: only as many as make room
        for (auto it = list.begin(); list.size() + 1 >= static_cast<size_t>(ckpt_max_) && it != list.end();) {
            if (it->req != ckpt_req_ && last != SIZE_MAX && it->n_tokens <= last + ckpt_step_) {
                it = list.erase(it);
                continue;
            }
            last = it->n_tokens;
            ++it;
        }
        while (!list.empty() && list.size() >= static_cast<size_t>(ckpt_max_)) list.erase(list.begin());
        log::verbose("slot", "lane %d: checkpoint at %zu tokens (%.1f MiB), %zu kept", seq, n_tokens,
                     static_cast<double>(size) / (1u << 20), list.size() + 1);
        list.push_back(std::move(c));
    }

    // Loads the newest checkpoint of `seq` at or below `limit` tokens; null
    // when there is none or loading failed (the state is then undefined and
    // the caller clears the sequence). Caller holds mu_.
    const Checkpoint* restore_ckpt_locked(int seq, size_t limit) {
        if (ckpt_stale_) {   // core/swa_window.h: without the view-write path, refused before any cell is touched
            log::info("slot", "lane %d: nothing restored (a q8_0 / q4_0 sliding-window cache cannot be restored on "
                              "%s by this build, whose llama.cpp lacks the view-write patch): full re-prefill", seq,
                      kBackendLabel);
            return nullptr;
        }
        const auto& list = ckpts_[static_cast<size_t>(seq)];
        for (auto it = list.rbegin(); it != list.rend(); ++it) {
            if (it->n_tokens > limit) continue;
            const auto t_restore = clock_type::now();
            if (llama_state_seq_set_data_ext(ctx_, it->state.data(), it->state.size(), seq,
                                             LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != it->state.size()) {
                log::warn("slot", "lane %d: loading the checkpoint at %zu tokens failed", seq, it->n_tokens);
                return nullptr;
            }
            log::info("slot", "lane %d resumes from its checkpoint at %zu tokens (%.1f MiB, restored in %.1f ms)", seq,
                      it->n_tokens, static_cast<double>(it->state.size()) / (1u << 20),
                      seconds_since(t_restore) * 1000.0);
            return &*it;
        }
        return nullptr;
    }

    // Checkpoints past `n` tokens no longer describe the lane. Caller holds mu_.
    void drop_ckpts_after_locked(int seq, size_t n) {
        auto& list = ckpts_[static_cast<size_t>(seq)];
        while (!list.empty() && list.back().n_tokens > n) list.pop_back();
    }

    // Restores a full sequence KV snapshot onto `seq` (caller holds mu_).
    bool restore_slot_state_locked(int seq, const std::vector<int>& tokens,
                                   const std::vector<uint8_t>& state) {
        if (ctx_ == nullptr || seq < 0 || seq >= lanes_ || tokens.empty() || state.empty())
            return false;
        llama_memory_t mem = llama_get_memory(ctx_);
        llama_memory_seq_rm(mem, seq, -1, -1);
        if (llama_state_seq_set_data(ctx_, state.data(), state.size(), seq) != state.size()) {
            llama_memory_seq_rm(mem, seq, -1, -1);
            slot_tokens_[static_cast<size_t>(seq)].clear();
            ckpts_[static_cast<size_t>(seq)].clear();
            log::warn("slot", "lane %d: restoring KV snapshot (%zu bytes) failed", seq, state.size());
            return false;
        }
        slot_tokens_[static_cast<size_t>(seq)] = tokens;
        ckpts_[static_cast<size_t>(seq)].clear();
        log::info("slot", "lane %d: restored KV snapshot (%zu tokens, %.1f MiB)", seq,
                  tokens.size(), static_cast<double>(state.size()) / (1u << 20));
        return true;
    }

    // RAII guard for arcint.priority == "background": saves the lane's KV,
    // token history, and checkpoints before a background turn and restores them
    // unconditionally on exit so interactive sessions keep their warm KV cache.
    struct PreserveKvGuard {
        LlamaBackend&           self;
        int                     seq;
        bool                    enabled;
        bool                    captured = false;
        std::vector<uint8_t>    saved_kv;
        std::vector<int>        saved_tokens;
        std::vector<Checkpoint> saved_ckpts;

        PreserveKvGuard(LlamaBackend& s, int q, bool en) : self(s), seq(q), enabled(en) {}

        void capture_locked() {
            if (!enabled || self.ctx_ == nullptr || seq < 0 || seq >= self.lanes_) return;
            const auto& have = self.slot_tokens_[static_cast<size_t>(seq)];
            if (have.empty()) return;
            const size_t sz = llama_state_seq_get_size(self.ctx_, seq);
            static constexpr size_t kMaxPreserveBytes = 2ull << 30;
            if (sz == 0 || sz > kMaxPreserveBytes) {
                log::verbose("slot", "lane %d: background preserve_kv skipped (state %zu bytes)",
                             seq, sz);
                return;
            }
            saved_kv.resize(sz);
            if (llama_state_seq_get_data(self.ctx_, saved_kv.data(), sz, seq) != sz) {
                saved_kv.clear();
                return;
            }
            saved_tokens = have;
            saved_ckpts  = self.ckpts_[static_cast<size_t>(seq)];
            captured     = true;
            log::verbose("slot", "lane %d: saved interactive KV (%zu tokens, %.1f MiB) for background turn",
                         seq, saved_tokens.size(), static_cast<double>(sz) / (1u << 20));
        }

        ~PreserveKvGuard() {
            if (!captured || self.ctx_ == nullptr) return;
            try {
                std::lock_guard<std::mutex> lk(self.mu_);
                llama_memory_t mem = llama_get_memory(self.ctx_);
                llama_memory_seq_rm(mem, seq, -1, -1);
                if (llama_state_seq_set_data(self.ctx_, saved_kv.data(), saved_kv.size(), seq) ==
                    saved_kv.size()) {
                    self.slot_tokens_[static_cast<size_t>(seq)] = std::move(saved_tokens);
                    self.ckpts_[static_cast<size_t>(seq)]       = std::move(saved_ckpts);
                    if (self.spec_) self.spec_->seq_rm(seq, 0);
                    log::verbose("slot", "lane %d: restored interactive KV after background turn", seq);
                } else {
                    llama_memory_seq_rm(mem, seq, -1, -1);
                    self.slot_tokens_[static_cast<size_t>(seq)].clear();
                    self.ckpts_[static_cast<size_t>(seq)].clear();
                    log::warn("slot", "lane %d: failed to restore interactive KV after background turn", seq);
                }
            } catch (...) {
            }
        }
    };

    bool is_stop(const SamplerParams& sp, int tok) const {
        if (!sp.ignore_eos && llama_vocab_is_eog(vocab_, tok)) return true;
        return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), tok) != sp.stop_token_ids.end();
    }

    // Fill the mask's ids for one request: the turn-ending ids from the
    // vocabulary, and the think tags from think_tag_pairs() — the same table
    // split_reasoning() uses. A tag that is one added token is blocked in the
    // logits; a tag this vocabulary spells as text is matched as text, because
    // there is no single logit to block (measured on the coder artifact).
    //
    // The tool-call grammar needs the block's state too (it is dormant while
    // the block is open), so the ids are filled for either switch; the mask
    // itself still engages only under think_eog_mask (Sampler).
    // Read once at load: the per-pair ids, and the flattened sets the mask reads.
    // A tag that fails the one-special-token rule stays -1 and keeps the text
    // behaviour for its role.
    ThinkBlockIds build_think_ids(ChatDialect dialect) const {
        ThinkBlockIds ids;
        ids.eog = eog_ids_;
        for (const auto& [open, close] : think_tag_pairs(dialect)) {
            const std::vector<int> o = tokenizer_->special_ids(open);
            const std::vector<int> c = tokenizer_->special_ids(close);
            const int oid = o.size() == 1 ? o.front() : -1;
            const int cid = c.size() == 1 ? c.front() : -1;
            // The neutral dialect splits by ids alone: a pair the vocabulary spells as text is
            // not guessed at, so it is left out (the text fallback is absent there).
            if (dialect.neutral() && (oid < 0 || cid < 0)) continue;
            ids.open_close_ids.emplace_back(oid, cid);
            if (oid >= 0) ids.open_ids.push_back(oid);
            if (cid >= 0) ids.close_ids.push_back(cid);
            ids.open_tags.emplace_back(open);
            ids.close_tags.emplace_back(close);
        }
        return ids;
    }

    // feyntalk W3.4: the context guard's budget at request start. The sampler
    // knows neither n_ctx nor the prompt's position, so the lane's cap and the
    // served prompt count arrive here; reserve 0 is the switch off and sets
    // nothing. Called before prepare_think_mask, so start_in_think_block() can
    // arm a prompt already inside the reserve at its first thinking token.
    // The lane's cap, not the process pool: a named lane's request cannot spill
    // into another lane's context.
    static void prepare_think_ctx(const SamplerParams& sp, int cap, int prompt_tokens,
                                  Sampler& sampler) {
        if (sp.think_ctx_reserve <= 0 && sp.think_budget <= 0) return;
        const int budget = think_turn_budget(cap, prompt_tokens, sp.think_ctx_reserve, sp.think_budget);
        sampler.set_think_ctx_budget(budget, sp.think_budget > 0 && budget == sp.think_budget
                                                 && (sp.think_ctx_reserve <= 0
                                                     || sp.think_budget < think_ctx_budget(cap, prompt_tokens, sp.think_ctx_reserve)));
    }

    void prepare_think_mask(const GenerationInput& in, Sampler& sampler) const {
        // llava: the answer row needs the same tracker, so the ids are set for
        // it too; the mask itself still engages only under think_eog_mask.
        // loop-guard: the detector needs the block's state and the closer id for
        // the slap, so it arms the tracker too.
        // feyntalk W3.4: the context guard needs the block's state and its own
        // closer id, the same pairing the slap uses.
        if (!in.sampler.think_eog_mask && !in.sampler.tool_grammar && !in.sampler.answer_configured()
            && in.sampler.loop_guard == LoopGuardMode::Off && in.sampler.think_ctx_reserve <= 0
            && in.sampler.think_budget <= 0)
            return;
        ThinkBlockIds ids = think_ids_for(in.dialect);
        ids.eog = eog_ids_;
        sampler.set_think_mask_ids(std::move(ids));
        sampler.start_in_think_block(in.think_open, in.think_closed);
    }

    // loop-guard: the nudge sentence's ids. The sampler forces one id a draw,
    // at a token boundary, so the decode loop emits/observes/decodes them like
    // any drawn token; it never tokenises inside sample(). Off is inert.
    void prepare_loop_guard(const GenerationInput& in, Sampler& sampler) const {
        if (in.sampler.loop_guard == LoopGuardMode::Off) return;
        sampler.set_loop_guard_nudge(tokenizer_->encode(kLoopGuardNudge));
        if (loop_guard_uses_door(in.sampler.loop_guard)) sampler.set_loop_guard_door(loop_door_ids_);
    }

    // clean-turns step 2: the request's tool-call grammar, handed to the
    // sampler, which drives it in every decode loop alike (sample() tests and
    // masks, observe() accepts -- in the verify walk only the tokens it keeps,
    // so a rejected draft never reaches the grammar). Off (the default), or no
    // tools whose calls are parsed: nothing, today's path exactly.
    std::unique_ptr<LlamaToolGrammar> prepare_tool_grammar(const GenerationInput& in, const std::vector<int>& prompt,
                                                           Sampler& sampler) const {
        if (!in.sampler.tool_grammar || in.tools.empty()) return nullptr;
        // the "runs" tier has no promise for the call form: refused by tier for a request too,
        // including a Qwen-dialect runs model whose template carries the form
        if (!runs_may_use_tool_grammar(tier_))
            throw InputError("tool_grammar: the 'runs' tier refuses the tool-call grammar; the call form is not promised");
        // the grammar is the Qwen call form (core/toolgrammar.cpp) or Inkling's: on a
        // Gemma 4 model a request that asks for it is refused, not run against the
        // wrong syntax
        if (dialect_.neutral())
            throw InputError("tool_grammar: the neutral dialect parses no tool calls");
        if (dialect_.gemma4() || dialect_.muse_glimmer())
            throw InputError("tool_grammar constrains the Qwen tool-call form; this model calls tools in its own form");
        // Inkling: the grammar stays dormant while the model thinks (operator,
        // 2026-11-26: the trigger fires outside the thinking block only), which
        // rests on the think-block tracker seeing the block's opener, the header
        // and <|content_thinking|>. A prompt that already ends with the header (an
        // Inkling 1 template's generation prompt; Inkling 2 Mini's template has
        // none) would hide the header from the tracker, so the thinking text would
        // reach the trigger: refused, not run half-constrained. Read from the
        // prompt's token ids (a request given as ids has no text), layout after
        // the header ignored; called before the prefill, so a refusal costs none.
        if (dialect_.inkling() &&
            prompt_ends_with_inkling_header(prompt, [&](int id) { return tokenizer_->decode_one(id); }))
            throw InputError("tool_grammar: the prompt ends with the assistant header (an Inkling 1 template's "
                             "generation prompt); the Inkling call grammar needs the model to write the header");
        const auto t0 = clock_type::now();
        auto       g  = std::make_unique<LlamaToolGrammar>(vocab_, in.tools, in.parallel_tool_calls, dialect_);
        log::verbose("grammar", "tool-call grammar: %zu tools, %zu bytes of GBNF, triggered by %s, built in %.1f ms",
                     in.tools.size(), g->gbnf().size(), g->trigger_is_token() ? "a token" : "a pattern",
                     seconds_since(t0) * 1e3);
        sampler.set_constraint(g.get());
        return g;
    }

    // One line a constrained request: how often the grammar overruled a draw,
    // and how often it desynced. The desync count lands on the per-request
    // stats line (handlers.cpp's decode line), not only in the log: a broken
    // constraint is an incident, and the request's numbers are where the
    // operator looks first (review B4). Detaches it from the sampler too: the
    // grammar is declared after the sampler, so it dies first, and the
    // sampler must not keep its address.
    static void report_tool_grammar(int seq, const LlamaToolGrammar* g, Sampler& sampler, GenerationStats& stats) {
        sampler.set_constraint(nullptr);
        if (g == nullptr) return;
        stats.grammar_desyncs = g->desync();
        if (g->late_trigger()) {
            stats.grammar_late_think = 1;
            // one line, no model text: the audit of the known limit
            // (core/toolgrammar.h): the dormancy covers the first thinking block only
            log::warn("grammar", "lane %d: the tool-call grammar triggered after a later thinking block opened in "
                      "this turn (dormant only inside the first)", seq);
        }
        log::info("grammar", "lane %d: tool-call grammar: %d draws masked%s", seq, g->rejections(),
                  g->broken() ? "; it gave up on a token outside it (error line above)" : "");
    }

    // loop-guard: the per-request counters into the stats struct, so the
    // decode line and the response object read the same numbers.
    static void report_loop_guard(int seq, Sampler& sampler, GenerationStats& stats) {
        const Sampler::LoopGuardCounts c = sampler.loop_guard_counts();
        stats.loop_detections  = c.detections;
        stats.loop_nudges      = c.nudges;
        stats.loop_slaps       = c.slaps;
        stats.loop_aborts      = c.aborts;
        stats.loop_self_closes = c.self_closes;
        stats.loop_door_masked = c.door_masked;
        stats.loop_door_eog_masked = c.door_eog_masked;
        stats.loop_context_closes    = c.ctx_closes;
        stats.loop_context_no_closer = c.ctx_no_closer;
        stats.loop_think_closes      = c.think_closes;
        stats.loop_context_token_index = c.ctx_forced_index;
        if (c.detections || c.nudges || c.slaps || c.aborts || c.self_closes || c.door_masked
            || c.door_eog_masked)
            log::info("loop-guard", "lane %d: detected %d, nudged %d, slapped %d, aborted %d, "
                      "self-closed %d, door masked %d, door EOG masked %d", seq,
                      c.detections, c.nudges, c.slaps, c.aborts, c.self_closes, c.door_masked,
                      c.door_eog_masked);
        if (c.ctx_closes || c.ctx_no_closer)
            log::info("context-guard", "lane %d: closed %d, no closer %d, forced at token %d", seq,
                      c.ctx_closes, c.ctx_no_closer, c.ctx_forced_index);
        // -vv, one line a request, on every request (no detection needed): a
        // decode path that feeds the think tracker once per emitted token
        // shows observe calls == emitted, the plain loop and the verify walk
        // alike.
        if (log::enabled(log::Level::Debug)) {
            const Sampler::ThinkFeedCounts f = sampler.think_feed_counts();
            log::debug("think-tracker", "lane %d: observe calls %d, emitted %d (thinking %d)", seq,
                       f.tracker_calls, f.emitted, f.thinking);
        }
    }

    // One llama_decode of n tokens of `seq` at positions [pos, pos + n), with
    // logits for the last one when `want_last`. Caller holds mu_.
    // A lane's step, handed to the combiner: its drafts (up to n_max after
    // id_last at pos), then the verify of [id_last, drafts...]
    struct StepReq {
        int                 seq     = 0;
        int                 id_last = 0;
        size_t              pos     = 0;
        int                 n_max   = 0;
        std::vector<int>*   draft   = nullptr;
        std::vector<int>*   batch   = nullptr;
        std::vector<float>* rows    = nullptr;
        // ARCINT_MTP_TRACE (exec/mtp_trace.h): the draft chain's probabilities,
        // handed to the drafter with the draft itself; the lane writes its line
        std::vector<float>* probs   = nullptr;
        bool                done    = false;
        int                 rc      = 0;
        double              t_propose = 0.0, t_verify = 0.0;
        bool                topk   = false;   // the verify logits readback uses the device top-k pairs
        int                 topk_k = 0;
        std::vector<float>   kval;            // [batch rows x k] values, sorted descending a row
        std::vector<int32_t> kids;            // the matching ids
        bool                vwalk     = false;   // the verify round's ids and decision come from the device reduction
        std::vector<int32_t> vids;               // the device's per-row first-index argmax ids, one a row
        int                 vaccepted = -1;      // the device's accepted count; -1: it did not answer
        int                 vbonus    = -1;      // the device's bonus id; -1: none
        bool                vneeds_host = true;  // true: the device did not answer, the rows were read
    };

    // a lane enters or leaves its decode loop; a leader waiting for it stops
    // waiting when it leaves
    void set_decoding(int seq, bool on) {
        std::lock_guard<std::mutex> lk(comb_mu_);
        comb_decoding_[static_cast<size_t>(seq)] = on;
        comb_stalled_[static_cast<size_t>(seq)]  = false;
        comb_cv_.notify_all();
    }

    // Steps of several lanes at once. The first lane to arrive leads: while
    // other lanes are in their decode loop and have not posted their step yet
    // it waits for them (at most comb_wait_), then, under mu_, drafts for every
    // posted step in shared draft steps, verifies them in one target decode and
    // hands each lane its drafts and rows. A lane that arrives meanwhile posts
    // for the next round. One lane alone runs at once, as before. A lane that
    // misses a round's deadline (its client stalls the emit, a long walk) is
    // not waited for again until it posts: a stalled lane costs the others one
    // wait, not one a step.
    int step_combined(StepReq& r) {
        std::unique_lock<std::mutex> ul(comb_mu_);
        comb_q_.push_back(&r);
        comb_stalled_[static_cast<size_t>(r.seq)] = false;
        comb_cv_.notify_all();
        while (!r.done) {
            if (comb_leader_) {
                comb_cv_.wait(ul);
                continue;
            }
            comb_leader_ = true;
            // the decoding lanes that are not stalled and have not posted
            auto missing = [&](bool mark) {
                bool any = false;
                for (size_t s = 0; s < comb_decoding_.size(); ++s) {
                    if (!comb_decoding_[s] || comb_stalled_[s]) continue;
                    bool posted = false;
                    for (const StepReq* q : comb_q_) posted |= q->seq == static_cast<int>(s);
                    if (posted) continue;
                    any = true;
                    if (mark) comb_stalled_[s] = true;
                }
                return any;
            };
            const auto deadline = clock_type::now() + comb_wait_;
            while (missing(false)) {
                if (comb_cv_.wait_until(ul, deadline) == std::cv_status::timeout) {
                    missing(true);
                    break;
                }
            }
            std::vector<StepReq*> reqs;
            reqs.swap(comb_q_);
            ul.unlock();
            int    rc = 0;
            double t_p = 0.0, t_v = 0.0;
            // a throw here would leave the other lanes waiting: every exception is a
            // failed step for the lanes in it
            try {
                std::lock_guard<std::mutex> lk(mu_);
                const auto             t0 = clock_type::now();
                std::vector<DraftPart> dparts;
                dparts.reserve(reqs.size());
                for (StepReq* q : reqs)
                    if (q->n_max > 0) dparts.push_back(DraftPart{ q->seq, q->id_last, q->pos, q->n_max, q->draft, q->probs });
                    else q->draft->clear();
                {
                    const FtracePhase ftp(dflash_ ? GGML_FTRACE_PHASE_OTHER : GGML_FTRACE_PHASE_MTP);
                    if (!dparts.empty()) spec_->draft_multi(dparts.data(), dparts.size());
                }
                t_p = seconds_since(t0);
                // llama_set_verify_walk_dev: arm the greedy verify's device reduction with each step's
                // own draft; a step without a draft (a one-row decode) disarms, so the flag never
                // outlives the round it was armed for. The CHECK arm keeps the host rows beside the
                // answer, to compare at tolerance 0.
                for (StepReq* q : reqs)
                    llama_set_verify_walk_dev(ctx_, q->vwalk ? q->draft->data() : nullptr,
                                              q->vwalk ? static_cast<int32_t>(q->draft->size()) : 0);
                llama_set_verify_walk_dev_check(ctx_, verify_walk_dev_check());
                const auto            t1 = clock_type::now();
                std::vector<SpecPart> parts;
                parts.reserve(reqs.size());
                for (StepReq* q : reqs) {
                    q->batch->assign(1, q->id_last);
                    q->batch->insert(q->batch->end(), q->draft->begin(), q->draft->end());
                    parts.push_back(SpecPart{ q->seq, q->batch->data(), q->batch->size(), q->pos, true });
                }
                // the rows below are read at the earlier parts' n summed: every part asks for all of its rows
                spec_require_all_logits(parts.data(), parts.size());
                // the rows of `idx` parts of `reqs`, decoded from batch offset 0
                auto copy_rows = [&](const std::vector<StepReq*>& qs) {
                    size_t off = 0;
                    for (StepReq* q : qs) {
                        const size_t n = q->batch->size();
                        if (q->topk) {
                            ++verify_topk_rounds_;   // the lever's fires: one a round the k pairs served (TQ #516)
                            const int k = q->topk_k;
                            q->kval.resize(n * k);
                            q->kids.resize(n * k);
                            std::vector<float>   tv(k);
                            std::vector<int32_t> ti(k);
                            for (size_t i = 0; i < n; ++i) {
                                if (!llama_get_logits_topk(ctx_, static_cast<int32_t>(off + i), tv.data(), ti.data())) return -1;
                                std::vector<int> ord(k);
                                for (int a = 0; a < k; ++a) ord[a] = a;
                                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return tv[a] > tv[b]; });
                                for (int a = 0; a < k; ++a) {
                                    q->kval[i * k + a] = tv[ord[a]];
                                    q->kids[i * k + a] = ti[ord[a]];
                                }
                                if (spec_topk_check()) {
                                    const float* row = llama_get_logits_ith(ctx_, static_cast<int32_t>(off + i));
                                    if (row == nullptr) return -1;
                                    std::vector<llama_token_data> sel(k);
                                    llama_top_k_from_logits(row, static_cast<int32_t>(n_vocab_), k, sel.data());
                                    ++verify_topk_rows_;
                                    bool diff = false;
                                    for (int a = 0; a < k; ++a)
                                        if (std::memcmp(&q->kval[i * k + a], &sel[a].logit, sizeof(float)) != 0 ||
                                            q->kids[i * k + a] != sel[a].id) diff = true;
                                    if (diff) ++verify_topk_diffs_;
                                    const float cut = sel[k - 1].logit;
                                    int nt = 0;
                                    for (size_t v = 0; v < n_vocab_; ++v) if (row[v] == cut) ++nt;
                                    if (nt > 1) ++verify_topk_ties_;
                                }
                            }
                        } else if (q->vwalk) {
                            // the greedy verify's device reduction: the ids and the decision, a few
                            // words; the rows stay on the card. A refusal (the kernel missing, a shape
                            // the reduction cannot read, a step combined with another lane's rows)
                            // reads the rows after all, and the CHECK arm reads them always, to
                            // compare at tolerance 0.
                            q->vids.assign(n, -1);
                            int32_t acc = -1, bon = -1, nh = 1;
                            if (llama_get_verify_walk_dev(ctx_, q->vids.data(), &acc, &bon, &nh)) {
                                q->vaccepted   = acc;
                                q->vbonus      = bon;
                                q->vneeds_host = false;
                                ++verify_walk_rows_;
                            } else {
                                q->vneeds_host = true;
                                ++verify_walk_fallbacks_;
                            }
                            if (q->vneeds_host || verify_walk_dev_check()) {
                                q->rows->resize(n * n_vocab_);
                                for (size_t i = 0; i < n; ++i) {
                                    const float* l = llama_get_logits_ith(ctx_, static_cast<int32_t>(off + i));
                                    if (l == nullptr) return -1;
                                    std::copy(l, l + n_vocab_, q->rows->begin() + static_cast<long>(i * n_vocab_));
                                }
                            }
                            if (verify_walk_dev_check() && !q->vneeds_host) {
                                // the device's ids against the host argmax of the same rows, tolerance 0;
                                // the decision is derived from the ids on the host (verify_walk_reduce),
                                // and the card test asks the reduction's own accepted/bonus
                                std::vector<int32_t> hids(n, -1);
                                for (size_t i = 0; i < n; ++i)
                                    hids[i] = Sampler::argmax(q->rows->data() + i * static_cast<size_t>(n_vocab_),
                                                              static_cast<size_t>(n_vocab_));
                                bool diff = false;
                                for (size_t i = 0; i < n; ++i) diff = diff || q->vids[i] != hids[i];
                                if (diff) ++verify_walk_diffs_;
                            }
                        } else {
                            q->rows->resize(n * n_vocab_);
                            for (size_t i = 0; i < n; ++i) {
                                const float* l = llama_get_logits_ith(ctx_, static_cast<int32_t>(off + i));
                                if (l == nullptr) return -1;
                                std::copy(l, l + n_vocab_, q->rows->begin() + static_cast<long>(i * n_vocab_));
                                ++verify_full_rows_;
                            }
                        }
                        off += n;
                    }
                    return 0;
                };
                const FtracePhase ftp(dspark_ ? GGML_FTRACE_PHASE_DSPARK_VERIFY : GGML_FTRACE_PHASE_DECODE);
                rc = spec_->decode_multi(parts.data(), parts.size());
                if (rc == 0) rc = copy_rows(reqs);
                for (StepReq* q : reqs) q->rc = rc;
                if (rc != 0 && reqs.size() > 1) {
                    // lane by lane, so only the lane that fails errors. A lane whose
                    // part the target already holds (the MTP context failing after the
                    // target's decode, an earlier ubatch of an uneven split) cannot be
                    // decoded twice: llama.cpp refuses positions that do not continue
                    // the sequence ("inconsistent sequence positions", measured with an
                    // injected failure), that lane errors and generate_spec clears it
                    for (size_t k = 0; k < reqs.size(); ++k) {
                        const FtracePhase ftp_k(dspark_ ? GGML_FTRACE_PHASE_DSPARK_VERIFY : GGML_FTRACE_PHASE_DECODE);
                        reqs[k]->rc = spec_->decode_multi(&parts[k], 1);
                        if (reqs[k]->rc == 0) reqs[k]->rc = copy_rows({ reqs[k] });
                    }
                }
                t_v = seconds_since(t1);
                if (reqs.size() > 1) {
                    ++n_combined_;
                    for (const SpecPart& p : parts)
                        if (p.n != parts[0].n) {
                            // a hybrid model's equal split then runs them one by one
                            ++n_uneven_;
                            break;
                        }
                }
            } catch (const std::exception& e) {
                log::error("slot", "a shared step failed: %s", e.what());
                for (StepReq* q : reqs) q->rc = -1;
            } catch (...) {
                for (StepReq* q : reqs) q->rc = -1;
            }
            ul.lock();
            for (StepReq* q : reqs) {
                q->t_propose = t_p;
                q->t_verify  = t_v;
                q->done      = true;
            }
            comb_leader_ = false;
            comb_cv_.notify_all();
        }
        return r.rc;
    }

    // --llama-dory-max-loops: the request's loop count for this lane. A re-prefill is decided here, before
    // the prefix match (the sites that can reuse cached cells: generate's match, generate_spec_lane's, the
    // multimodal and speech paths, which clear the lane; a projector and the speech path are refused with
    // the flag at the start by dory_option_refusal, a drafter at the context below). Caller holds mu_.
    void dory_prepare_locked(int seq, const GenerationInput& in, std::vector<int>& have, GenerationStats& stats) {
        if (!dory_turn_) return;
        const int unit = status_.dory.loops;
        const int want = dory_run_loops(in.dory_loops, unit);
        if (want < 1 || want > status_.dory.max_loops)
            throw std::runtime_error(log::format("dory: a request for %d loops; this unit serves 1 to %d", want, status_.dory.max_loops));
        int&         cur       = slot_loops_[static_cast<size_t>(seq)];
        const size_t held      = have.size();
        const int    was       = cur;
        const bool   reprefill = dory_reuse(cur, want, held) == DoryReuse::Reprefill;
        if (reprefill) {
            llama_memory_seq_rm(llama_get_memory(ctx_), seq, -1, -1);
            have.clear();
            ckpts_[static_cast<size_t>(seq)].clear();
        }
        cur                  = want;
        stats.dory_loops     = want;
        stats.dory_reprefill = reprefill;
        if (reprefill)
            log::info("slot", "lane %d: dory %d loop%s, the slot held %zu tokens written at %d: re-prefill", seq, want,
                      want == 1 ? "" : "s", held, was);
        else
            log::info("slot", "lane %d: dory %d loop%s, no re-prefill (%zu tokens held)", seq, want, want == 1 ? "" : "s", held);
    }

    bool decode_locked(int seq, const int* toks, size_t n, size_t pos, bool want_last) {
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
        // the count is the context's, and another lane's request may have set it since: set it before
        // every decode, under the lock that serialises them (one llama_decode carries one lane's rows here)
        if (dory_turn_) {
            const int want = slot_loops_[static_cast<size_t>(seq)];
            if (want != dory_ctx_loops_) {
                if (!llama_set_dory_loops(ctx_, static_cast<uint32_t>(want))) {
                    log::error("llama", "llama_set_dory_loops(%d) refused", want);
                    return false;
                }
                dory_ctx_loops_ = want;
            }
        }
#endif
#ifdef ARCINT_LLAMA_LOOP_PASSES
        // the context's count, set once at the load, and nothing here changes it: the only thing that
        // loses it is a memory clear, which the loop series makes a no-op for this arch. A context
        // that no longer runs the served count would be an unlogged serving difference at the answer.
        if (loop_passes_ask_ > 0) {
            const uint32_t here = llama_get_loop_passes(ctx_);
            if (static_cast<int>(here) != loop_passes_ask_) {
                log::error("llama", "the context runs %u passes, not the served %d", here, loop_passes_ask_);
                return false;
            }
        }
#endif
        llama_batch_ext* b = llama_batch_ext_init(ctx_);
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(b, seq, toks[i]);
            if (idx < 0) {
                log::error("llama", "llama_batch_ext_add_token returned %d", idx);
                llama_batch_ext_free(b);
                return false;
            }
            const llama_pos p = static_cast<llama_pos>(pos + i);
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_logits(b, idx, want_last && i + 1 == n);
        }
        const int r = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (r != 0) log::error("llama", "llama_process returned %d", r);
        return r == 0;
    }

    // The row for the sampler: a copy, because the sampler works on it outside the context's lock and
    // another lane's decode would overwrite llama's row meanwhile. ARCINT_LOGITS_INPLACE (default on) with one lane:
    // llama's own row (the sampler's masks and penalties land in it; the next decode rewrites it whole).
    float* logits_row_locked(std::vector<float>& out) {
        static const bool inplace = [] { const char* e = std::getenv("ARCINT_LOGITS_INPLACE"); return e == nullptr || std::atoi(e) != 0; }();   // default on, =0 turns it off
        if (inplace && lanes_ == 1) {
            float* l = llama_get_logits_ith(ctx_, -1);
            ggml_stage_mark(8, 0);
            if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
            ggml_stage_mark(3, 1);
            return l;
        }
        copy_logits_locked(out);
        return out.data();
    }

    long greedy_device_rows_ = 0;   // ARCINT_GREEDY_DEVICE: draws that needed the row after all
    long mask_dev_draws_ = 0, mask_dev_rows_ = 0, mask_dev_mismatch_ = 0;   // ARCINT_MASK_DEV: the masked argmax draws
    uint64_t verify_topk_rows_ = 0, verify_topk_diffs_ = 0, verify_topk_ties_ = 0, verify_full_rows_ = 0,
             verify_topk_rounds_ = 0;   // TQ #516: the rounds the device's k pairs served (the lever's fires)
    uint64_t verify_walk_rows_ = 0, verify_walk_diffs_ = 0, verify_walk_fallbacks_ = 0, verify_walk_row_reads_ = 0;
    long greedy_device_draws_ = 0, greedy_device_mismatch_ = 0;

    // One embedding decode of n tokens of `seq` at positions [pos, pos + n):
    // decode_locked with EVERY token an output instead of the last one, which
    // is what a pooled embedding requires (llama-context.cpp: "pooled embedding
    // requires that all tokens are output"). At the pin the per-token flag is
    // one flag (include/llama.h: set_output_embd and set_output_logits are
    // equivalent); the context decides from cparams.embeddings which of the two
    // its graph builds. Caller holds mu_.
    bool decode_embd_locked(int seq, const int* toks, size_t n, size_t pos) {
        llama_batch_ext* b = llama_batch_ext_init(ctx_);
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(b, seq, toks[i]);
            if (idx < 0) {
                log::error("llama", "llama_batch_ext_add_token returned %d", idx);
                llama_batch_ext_free(b);
                return false;
            }
            const llama_pos p = static_cast<llama_pos>(pos + i);
            llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_output_embd(b, idx, true);
        }
        const int r = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (r != 0) log::error("llama", "llama_process returned %d", r);
        return r == 0;
    }

    void copy_logits_locked(std::vector<float>& out) {
        const float* l = llama_get_logits_ith(ctx_, -1);
        ggml_stage_mark(8, 0);
        if (l == nullptr) throw std::runtime_error("llama.cpp returned no logits");
        std::copy(l, l + n_vocab_, out.begin());
        ggml_stage_mark(3, 0);
    }

    std::string             expert_profile_;   // --llama-expert-profile, alive for the load
#ifdef ARCINT_LLAMA_EXPERT_CACHE
    llama_expert_cache_info ec_prev_{};        // the counters at the previous request's end
    std::vector<size_t>     expert_cache_bytes_dev_;   // --llama-expert-cache A,B, alive for the load
#endif
#ifdef ARCINT_LLAMA_EXPERT_CACHE_DEV
    std::vector<llama_expert_cache_info> ec_prev_dev_;   // per card's cache, the same
#endif
    slot_loan::Rule   loan_rule_;              // --llama-slot-loan (disabled unless the API is there)
    uint32_t          loan_chunk_ = 0;         // --llama-loan-chunk (0: the prefill chunk)
    // the prefill-slot-loan's request scope: begin before the prompt's first
    // ubatch, end after its last (explicitly, before the last token's decode;
    // the destructor is the path a throw or a cancellation takes)
    // false: the prefill was cancelled (a gone client, a stop signal); the
    // scope's destructor has returned the loan by the time the caller sees it,
    // so the next request never starts with a loan out
    template <class Prefill>
    bool prefill_with_loan_locked(const std::vector<int>& prompt, size_t from, size_t to, std::vector<int>& have,
                                  Prefill&& prefill) {
#ifdef ARCINT_LLAMA_SLOT_LOAN
        const size_t left = to > from ? to - from : 0;
        slot_loan::Scope loan(loan_rule_, loan_chunk_,
#if defined(ARCINT_SLOT_LOAN_RED) && ARCINT_SLOT_LOAN_RED == 1
                              [this](uint32_t chunk) -> bool {
                                  // the red case (a card row): the loan goes out, then begin throws before it reports
                                  (void) llama_context_slot_loan_begin(ctx_, chunk);
                                  throw std::runtime_error("the red case: the slot loan's begin threw");
                              },
#else
                              [this](uint32_t chunk) { return llama_context_slot_loan_begin(ctx_, chunk); },
#endif
                              [this]() { return llama_context_slot_loan_end(ctx_); });
        loan.begin(left);
        // a begin that threw left the loan's state unknown: no prefill on it
        if (loan.begin_threw()) throw std::runtime_error(slot_loan::failure_text(loan));
        if (!prefill(prompt, from, to, have)) return false;
        loan.end();   // before the caller's last-token decode: the refill's wait precedes it
        if (const char* why = slot_loan::failure_text(loan)) throw std::runtime_error(why);
        return true;
#else
        return prefill(prompt, from, to, have);
#endif
    }
    // --device GPU.0,GPU.1 --llama-layer-split K: the cards (null-terminated),
    // the MTP model's card, the split; alive for the load
    std::vector<ggml_backend_dev_t> devs_;
    std::vector<ggml_backend_dev_t> mtp_devs_;
    std::vector<float>              tensor_split_;
    // --llama-cpu-moe's tensor patterns, alive for the load
    std::vector<std::string>                       cpu_moe_patterns_;
    std::vector<llama_model_tensor_buft_override> buft_overrides_;
    // --llama-dory-loops / --llama-dory-kv as metadata overrides of the load (libllama's
    // model-loader reads them in place of the file's value); zero-terminated, kept for the load
    std::vector<llama_model_kv_override>          kv_overrides_;
    llama_model*                          model_ = nullptr;
    llama_model*                          mtp_model_ = nullptr;   // --llama-mtp-gguf
    llama_model*                          dflash_model_ = nullptr;   // --llama-dflash-gguf
    bool                                  dflash_    = false;     // the drafter is a dflash GGUF's (DFlash2 or DSpark)
    bool                                  dspark_    = false;     // ... and that drafter is Inkling 2's DSpark
    bool                                  eagle3_v2_       = false;   // ... or Neutrino-2's EAGLE-3 v2 NF4
    bool                                  dory_loop_draft_ = false;   // --llama-dory-loop-draft: Dory 2.0 self-speculation head
    llama_context*                        ctx_   = nullptr;
#ifdef ARCINT_MTMD
    mtmd_context*                         mctx_  = nullptr;   // --mmproj (libmtmd)
    mtmd_gen_audio_info                   tts_info_{};   // mtmd_gen_audio_get_info(mctx_)
    // One profile per enrolled voice (D5): the name the API takes, the voice's
    // own language and its reference recording's path. Names only reach the
    // API; the path never leaves this process and the bytes never leave the
    // host (the profile directory is operator-local).
    struct TtsProfile {
        std::string name;
        std::string language;
        std::string reference_wav;
        bool        enabled = false;
    };
    std::unordered_map<std::string, TtsProfile> tts_profiles_;
    std::string                                 tts_lang_ = "de";   // --tts-lang
    // one gen_audio pipeline per lane, lazily built and reused: its special
    // token cache and token-embedding copy survive across requests (the
    // reference builds one for the process) and set_input() resets its
    // per-generation state.
    std::vector<std::unique_ptr<mtmd_helper::gen_audio>> tts_gen_;
#endif
    const llama_vocab*                    vocab_ = nullptr;
    std::unique_ptr<LlamaTokenizer>       tokenizer_;
    // Every id llama_vocab_is_eog() answers for: exactly the set is_stop() ends
    // on, so the mask and the stop check cannot drift apart.
    std::vector<int>                      eog_ids_;
    // The think tags' ids, read from the vocabulary ONCE at load. The per-shape
    // ids prepare_think_mask() hands to each request and the reasoning split
    // reads are these; a tag that is not one special token stays -1 and keeps
    // the text fallback for its role.
    ThinkBlockIds                         think_ids_qwen_;   // the Qwen pair alone
    ThinkBlockIds                         think_ids_ext_;    // the full tag family
    ThinkBlockIds                         think_ids_gemma_;  // Gemma 4's channel
    ThinkBlockIds                         think_ids_inkling_;  // Inkling's message framing
    ThinkBlockIds                         think_ids_harmony_;  // GPT-OSS's channel framing
    ThinkBlockIds                         think_ids_muse_glimmer_;  // Muse Glimmer's recipient framing
    ThinkBlockIds                         think_ids_neutral_;  // the "runs" tier: id-only tags
    ChatDialect                           dialect_;          // the admitted model's tags and call form
    AdmissionTier                         tier_ = AdmissionTier::Runs;   // the admission decision's tier
    AdmittedModel                         admitted_model_ = AdmittedModel::None;
    bool llama2_7b_ = false;           // the GPU tables' model: no chat template
    std::unique_ptr<minja::chat_template> template_;
    std::string                           template_src_;
    // W6a review finding 3: the material's lazy build and caches. Never on the
    // generation path; the mutex covers the one build.
    mutable std::mutex                    material_mu_;
    mutable bool                          material_built_ = false;
    mutable std::atomic<bool>             material_failed_{false};
    mutable std::string                   renderer_hash_;         // set at build; survives the tree's drop
    mutable std::string                   renderer_material_json_;
    std::string                           gguf_path_;          // for the lazy GGUF metadata parse
    std::string                           template_source_;    // "gguf", "file" or "chatml-fallback"
    ModelStatus                           status_;
    size_t                                n_vocab_ = 0;
    // loop-guard door ids, scanned once at load from the vocabulary pieces
    std::vector<int>                      loop_door_ids_;
    int                                   lanes_   = 1;
    int                                   n_ctx_   = 0;   // the first lane's cap (status, the load line)
    bool                                  named_   = false;   // --lane-ctx: kv_unified, a cap per lane
    bool                                  windows_ = false;   // named lanes: a KV cell window per lane (0026)
    std::vector<int>                      cap_;       // per lane (seq): its context
    int                                   n_batch_ = 2048;
    mutable std::mutex                    mu_;    // llama_context is not thread-safe: one call at a time
    // the step combiner (step_combined)
    std::mutex                            comb_mu_;
    std::condition_variable               comb_cv_;
    std::vector<StepReq*>                 comb_q_;
    bool                                  comb_leader_   = false;
    std::vector<bool>                     comb_decoding_;   // per lane: in its decode loop
    std::vector<bool>                     comb_stalled_;    // per lane: missed a round's deadline
    // the looped 27B: the frame that sets the pass count once per context (patch 0415). The count
    // belongs to the context, not to a lane and not to a request: dory keeps a per-lane value so a
    // request can raise or lower it between decodes and a change clears that lane's memory. There is
    // no per-request knob for the loop, and the geometry cannot answer whether a lane's cached GDN
    // states already hold the recurrent span, so the count is fixed for the process and every lane's
    // cells are written at it. want is the flag's number (0: off, the context keeps the engine's
    // default), got is what llama_get_loop_passes answered after the set.
    int                                   loop_passes_ask_ = 0;  // --llama-qwen35-loop-passes (0: off)
    LoopServed                            loop_;                 // what the load installed and the context runs
    uint64_t                              n_combined_    = 0;   // steps shared with another lane's
    uint64_t                              n_uneven_      = 0;   // of them, verifies of different lengths
    std::chrono::microseconds             comb_wait_{ 20000 };
    std::vector<std::vector<int>>         slot_tokens_;
    bool                                  dory_turn_      = false;   // --llama-dory-max-loops is on
    int                                   dory_ctx_loops_ = 0;       // the count the context is set to
    std::vector<int>                      slot_loops_;               // per lane: the count its cached cells were written at
    std::unique_ptr<LlamaSpec>            spec_;      // --llama-mtp, --llama-dflash-gguf
    int                                   n_draft_ = 0;
    std::atomic<unsigned long long>       mtp_req_{0};   // requests served, the trace's `req`

    // the floor the trace's line records: --llama-mtp-min-p for the head,
    // --llama-dflash-min-p for a DFlash/DSpark drafter (its selector's stop)
    double                                mtp_min_p_ = 0.0;
    int                                   mtp_depth_max_ = 0;   // --llama-mtp-depth-max (exec/spec_depth.h): 0 off
    // --llama-checkpoints: per lane, the recurrent state at token counts the
    // lane's tokens still match, oldest first
    std::vector<std::vector<Checkpoint>>  ckpts_;
    bool                                  ckpt_on_   = false;   // a hybrid or recurrent model, or a window-sized SWA cache, N > 0
    bool                                  ckpt_stale_ = false;   // q8_0/q4_0 SWA cells without the view-write path: no checkpoints (swa_window.h)
    bool                                  swa_window_ = false;   // --llama-swa-window: the SWA cache holds n_swa + ubatch
    int                                   n_swa_      = 0;       // llama_model_n_swa of the loaded model
    size_t                                ckpt_empty_bytes_ = 0;   // a checkpoint's partial state of an empty lane: no SWA cells
    bool                                  ckpt_no_swa_warned_ = false;   // one warning, not one a checkpoint
    bool                                  kv_stream_paged_ = false;   // the start probe: the card takes paged FA
    int                                   ckpt_max_  = 32;
    size_t                                ckpt_step_ = 8192;
    uint64_t                              ckpt_req_  = 0;
    std::vector<int>                      user_start_;   // a user message's first tokens
    int                                   n_ubatch_  = 512;
};

}  // namespace

std::unique_ptr<Backend> make_llama_backend(const Config& cfg, int n_ctx) {
    return std::make_unique<LlamaBackend>(cfg, n_ctx);
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
