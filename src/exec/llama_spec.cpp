// The MTP drafter for the libllama engine (llama_spec.h), on libllama alone:
// the single-head case of llama.cpp's draft-mtp (common/speculative.cpp,
// common_speculative_impl_draft_mtp, at the pinned commit). llama.cpp's
// common library is not linked: it compiles another cpp-httplib (0.58)
// next to arcint's (0.18) into one binary.
//
// The target context outputs the hidden row the MTP head takes (its "nextn"
// embedding) for every token. The MTP context holds, at position q, token q
// paired with the target's row of position q - 1, so its KV follows the
// target's. A target batch leaves its rows pending until the tokens that
// follow them are known: a prompt's are, a verify's are once the walk has
// accepted a drafts (accept). draft() then decodes rows 0..a, each with the
// token that followed it -- the accepted drafts, then the token the walk
// drew -- and the last row's output is draft 0, as Strata pairs the window
// with the target's picks (src/core/mtp.cpp:771-800): one MTP forward a
// cycle fewer than pairing each verify token with the previous row and
// drafting from there (llama.cpp's draft-mtp). Further drafts feed each
// drafted token with the MTP head's own row; they leave the MTP context
// before the verify. A target decode that finds rows still pending (no draft
// was asked for) writes them first, with its own first token.
//
// With a draft vocabulary (--llama-mtp-vocab) the MTP context returns its
// head input rows (unmasked nextn rows) and no logits, and DraftHead scores
// those token rows of the output head only, on the model's device: Strata
// (mtp.hpp:156, 106,299 rows), NInfer (131,072) and HyperQwen (40,960) draft
// from such a subset, where llama.cpp reads all 248,320 rows a draft step.
// A hyper-connection model (Qwen3.8-Flash-Next: four streams of 2,560) returns
// the streams; the head takes their mix (qwen4exp.cpp's build_hc_mix with the
// nextn.hc_head_* weights), which DraftHead computes before the rows.
#include "exec/draft_policy.h"   // --llama-mtp-policy cost (campaign research-mtp-width-policy 5.2)
#include "exec/draft_stop.h"   // the min-p stop rule, host form (ARCINT_MTP_MIN_P_DEV)
#include "exec/llama_spec.h"

#ifdef ARCINT_LLAMA

#include <fcntl.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>
#include <llama-ext.h>   // staging API of the pinned llama.cpp: nextn embeddings
#include <llama-expert-route-trace.h>   // the trace's sidecar name (contrib/llama.cpp 0069)
#include <llama.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <fstream>
#include <sstream>

#include "exec/ftrace_phase.h"
#include "exec/mtp_capture.h"
#include "exec/mtp_trace.h"
#include "exec/spec_state.h"
#include "exec/token_ids.h"
#include "util/log.h"

namespace lgc {
namespace {

// The accept sidecar of the routing trace (campaign expert-foresight, stage
// 0). The expert cache in libllama records a graph's routing but cannot see
// the sampler, so which of a verify's drafts the walk accepted is written
// here, beside the trace: LLAMA_EXPERT_ROUTE_TRACE=<path> gives both files,
// one line a decode graph (a single lane). A line's `pos` is the graph's first
// position and `rows` its token count (1 + drafts, so a decode graph with no
// drafts has its line too); the replay aligns lines to graphs BY POSITION --
// a prompt's 4-token checkpoint tail is a PROMPT graph and would scramble an
// order -- and fails loudly on a missing position or a count mismatch. Off and
// free when the variable is unset.
static void trace_accept(int pos, int rows, int n_accepted) {
    static std::mutex mu;
    static std::FILE * f = nullptr;
    static std::string name;
    static int ord = 0;
    if (!llama_expert_route_trace_enabled()) {
        return;   // one cached bool when the trace is off, no string built
    }
    std::lock_guard<std::mutex> lk(mu);
    // beside the CURRENT trace file (libllama rotates it at its size cap):
    // when the name moves, so does this sidecar, and each file keeps its own
    const std::string want = llama_expert_route_trace_sidecar();
    if (want.empty()) {
        return;
    }
    if (name != want) {
        if (f != nullptr && f != reinterpret_cast<std::FILE *>(-1)) std::fclose(f);
        f = std::fopen(want.c_str(), "a");
        name = want;
        ord = 0;   // a new file's lines start at 1, aligned by pos anyway
        if (f == nullptr) {
            f = reinterpret_cast<std::FILE *>(-1);
            return;
        }
    }
    if (f == reinterpret_cast<std::FILE *>(-1)) {
        return;
    }
    ++ord;
    std::fprintf(f, "verify %d pos %d rows %d accepted %d\n", ord, pos, rows, n_accepted);
    std::fflush(f);
}

// The output head's rows of a token subset, on the device the output head
// runs on (the one card, or a layer split's last):
// read from the GGUF in its own quantization, multiplied with a draft step's
// head input, the subset's argmax mapped back to a token id.
class DraftHead {
public:
    ~DraftHead() {
        if (buf_ != nullptr) ggml_backend_buffer_free(buf_);
        if (ctx_ != nullptr) ggml_free(ctx_);
        if (be_ != nullptr) ggml_backend_free(be_);
    }

    // n_in: the row the MTP context returns (n_embd_out), n_embd: the head's
    // input (n_embd); they differ by the hyper-connection streams.
    // rows_gguf: the served file, where output.weight is read when `gguf` (the
    // MTP head file) has none (patch 0105: a head file without the LM head);
    // empty or equal to `gguf`: no second place to look
    bool init(const std::string& gguf, const std::string& rows_gguf, const std::string& ids_path, int n_in, int n_embd,
              int n_vocab, float min_p, std::string& err) {
        std::ifstream f(ids_path, std::ios::binary);
        if (!f) {
            err = "cannot read " + ids_path;
            return false;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        const bool json = ids_path.size() >= 5 && ids_path.compare(ids_path.size() - 5, 5, ".json") == 0;
        if (!parse_token_ids(ss.str(), json, n_vocab, ids_, err)) {
            err = ids_path + ": " + err;
            return false;
        }

        // the head's rows: output.weight, n_vocab rows of n_embd, in whichever
        // shard of a split GGUF holds it (Flash-Next: the second of three)
        std::string     file;
        gguf_context*   g  = nullptr;
        int64_t         ti = -1;
        bool from_served = false;
        if (!find_tensor(gguf, "output.weight", file, g, ti, err)) {
            if (rows_gguf.empty() || rows_gguf == gguf) return false;
            err.clear();
            if (!find_tensor(rows_gguf, "output.weight", file, g, ti, err)) return false;
            from_served = true;
        }
        const ggml_type type      = gguf_get_tensor_type(g, ti);
        const size_t    row_bytes = ggml_row_size(type, n_embd);
        const size_t    off       = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti);
        const size_t    size      = gguf_get_tensor_size(g, ti);
        gguf_free(g);
        if (size != row_bytes * static_cast<size_t>(n_vocab)) {
            err = "output.weight is not " + std::to_string(n_vocab) + " rows of " + std::to_string(n_embd);
            return false;
        }
        std::vector<uint8_t> rows(row_bytes * ids_.size());
        const int fd = ::open(file.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + file;
            return false;
        }
        bool ok = true;
        for (size_t i = 0; i < ids_.size() && ok; ++i) {
            const off_t at = static_cast<off_t>(off + row_bytes * static_cast<size_t>(ids_[i]));
            ok = ::pread(fd, rows.data() + i * row_bytes, row_bytes, at) == static_cast<ssize_t>(row_bytes);
        }
        // device-bound bytes: not kept twice in the page cache
        ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(size), POSIX_FADV_DONTNEED);
        ::close(fd);
        if (!ok) {
            err = "short read of output.weight from " + file;
            return false;
        }

        // the stream mix's weights, from the file that holds output.weight
        const int hc = n_in / n_embd;
        if (from_served && n_in != n_embd) {
            err = "the hyper-connection weights are read from the file that holds output.weight: a head file "
                  "without output.weight cannot serve a model with hyper-connection streams";
            return false;
        }
        std::vector<uint8_t> hc_norm, hc_down, hc_up;
        ggml_type            t_norm = GGML_TYPE_F32, t_down = GGML_TYPE_F32, t_up = GGML_TYPE_F32;
        int64_t              hc_lr  = 0;
        float                eps    = 0.0f;
        if (n_in != n_embd) {
            if (n_in % n_embd != 0) {
                err = "the MTP rows (" + std::to_string(n_in) + ") are not streams of the head's " + std::to_string(n_embd);
                return false;
            }
            int64_t lr_down = 0, lr_up = 0;
            if (!read_suffix(file, "nextn.hc_head_norm.weight", static_cast<size_t>(n_in), t_norm, hc_norm, nullptr, err) ||
                !read_suffix(file, "nextn.hc_head_down.weight", static_cast<size_t>(n_in), t_down, hc_down, &lr_down, err) ||
                !read_suffix(file, "nextn.hc_head_up.weight", 0, t_up, hc_up, &lr_up, err)) {
                return false;
            }
            hc_lr = lr_down;
            if (t_norm != GGML_TYPE_F32 || hc_lr <= 0 || static_cast<size_t>(hc_up.size()) != ggml_row_size(t_up, hc_lr) * n_in) {
                err = "unexpected nextn.hc_head_* shapes or types in " + file;
                return false;
            }
            gguf_context* gm = gguf_init_from_file(file.c_str(), gguf_init_params{ true, nullptr });
            if (gm != nullptr) {
                const int64_t ka = gguf_find_key(gm, "general.architecture");
                if (ka >= 0) {
                    const int64_t ke = gguf_find_key(gm, (std::string(gguf_get_val_str(gm, ka)) + ".attention.layer_norm_rms_epsilon").c_str());
                    if (ke >= 0) eps = gguf_get_val_f32(gm, ke);
                }
                gguf_free(gm);
            }
            if (eps <= 0.0f) {
                err = "no attention.layer_norm_rms_epsilon in " + file;
                return false;
            }
        }

        // the output head's card: the build's one GPU backend is OpenCL, and
        // the engine pins its devices before the model loads
        // (backend_llama.cpp). With one card it is that card; under
        // --llama-layer-split the last, where the output head and the MTP
        // model run
        ggml_backend_dev_t dev = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) dev = ggml_backend_dev_get(i);
        if (dev == nullptr || (be_ = ggml_backend_dev_init(dev, nullptr)) == nullptr) {
            err = "no GPU backend for the draft head";
            return false;
        }
        ggml_init_params ip{ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, /*no_alloc=*/true };
        ctx_ = ggml_init(ip);
        w_   = ggml_new_tensor_2d(ctx_, type, n_embd, static_cast<int64_t>(ids_.size()));
        h_   = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, n_in);
        ggml_tensor* x = h_;
        ggml_tensor *wn = nullptr, *wd = nullptr, *wu = nullptr;
        if (hc > 1) {
            // build_hc_mix (inject none): grouped RMS norm, down, silu(x / hc), up,
            // the sigmoid gate, the mean over the streams; the same op order
            wn = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, n_embd, hc);
            wd = ggml_new_tensor_2d(ctx_, t_down, n_in, hc_lr);
            wu = ggml_new_tensor_2d(ctx_, t_up, hc_lr, n_in);
            ggml_tensor* xn = ggml_mul(ctx_, ggml_rms_norm(ctx_, ggml_reshape_2d(ctx_, h_, n_embd, hc), eps), wn);
            xn              = ggml_reshape_1d(ctx_, xn, n_in);
            ggml_tensor* lo = ggml_silu(ctx_, ggml_scale(ctx_, ggml_mul_mat(ctx_, wd, xn), 1.0f / static_cast<float>(hc)));
            ggml_tensor* g  = ggml_mul(ctx_, xn, ggml_sigmoid(ctx_, ggml_mul_mat(ctx_, wu, lo)));
            ggml_tensor* m  = ggml_cont(ctx_, ggml_view_1d(ctx_, g, n_embd, 0));
            for (int c = 1; c < hc; ++c)
                m = ggml_add(ctx_, m, ggml_view_1d(ctx_, g, n_embd, static_cast<size_t>(c) * n_embd * sizeof(float)));
            x = ggml_scale(ctx_, m, 1.0f / static_cast<float>(hc));
        }
        out_ = ggml_mul_mat(ctx_, w_, x);   // [ids_.size(), 1]
        // ARCINT_DRAFT_HEAD_ARGMAX_DEV=1: the head's argmax and its top-1 probability in the graph, so a
        // draft step reads 4 or 8 bytes instead of the whole subset row. Off by default, and only when the
        // backend serves GGML_OP_ARGMAX: the nodes join the one graph the head computes, so an op the device
        // refuses would cost the head's product as well - the check below is the precondition, and a refusal
        // keeps today's graph and says so once.
        {
            const char * e = std::getenv("ARCINT_DRAFT_HEAD_ARGMAX_DEV");
            argmax_dev_ = e != nullptr && std::atoi(e) != 0;
        }
        if (argmax_dev_) {
            ggml_tensor * flat = ggml_reshape_1d(ctx_, out_, static_cast<int64_t>(ids_.size()));
            arg_  = ggml_argmax(ctx_, flat);           // I32 [1]: the first of equal maxima, std::max_element's rule
            // [1]: the subset's softmax at that index - the softmax row viewed as one row a token so
            // get_rows picks that one element (a get_rows over the [ids] row as a [n_embd=ids,1] tensor
            // would copy the whole row, not one value)
            prob_ = ggml_get_rows(ctx_, ggml_reshape_2d(ctx_, ggml_soft_max(ctx_, flat), 1, static_cast<int64_t>(ids_.size())), arg_);
            if (!ggml_backend_supports_op(be_, arg_) || !ggml_backend_supports_op(be_, prob_)) {
                log::warn("mtp", "draft head: the backend does not serve ARGMAX/GET_ROWS; the full row is read (ARCINT_DRAFT_HEAD_ARGMAX_DEV ignored)");
                argmax_dev_ = false;
                arg_ = prob_ = nullptr;
            }
        }
        // ARCINT_MTP_MIN_P_DEV: the min-p stop decided in the graph, on the probability prob_ already
        // computed (the exact softmax, no lmax - 16 cut - the cut form differs by at most (n - 1) * e^-16,
        // exec/draft_stop.h). This ggml has no comparison op, so the predicate is the relu margin
        // relu(floor - prob_): nonzero exactly when prob_ < floor, and relu(0) = 0 keeps the strictness
        // (a probability equal to the floor is not below it). Only with a floor: at min_p <= 0 the chain
        // has no stop to decide, and no probability is computed for it. A backend that does not serve
        // RELU/SUB keeps today's host comparison and says so once.
        min_p_ = min_p;
        if (argmax_dev_ && min_p > 0.0f) {
            thr_   = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, 1);   // the floor, set after the allocation
            below_ = ggml_relu(ctx_, ggml_sub(ctx_, thr_, prob_));
            if (!ggml_backend_supports_op(be_, below_)) {
                log::warn("mtp", "draft head: the backend does not serve RELU/SUB; the min-p stop stays on the host (ARCINT_MTP_MIN_P_DEV ignored)");
                below_ = thr_ = nullptr;
            }
        }
        gf_  = ggml_new_graph(ctx_);
        ggml_build_forward_expand(gf_, out_);
        if (argmax_dev_) {
            ggml_build_forward_expand(gf_, arg_);
            ggml_build_forward_expand(gf_, prob_);
            if (below_ != nullptr) ggml_build_forward_expand(gf_, below_);
        }
        buf_ = ggml_backend_alloc_ctx_tensors(ctx_, be_);
        if (buf_ == nullptr) {
            err = "cannot allocate the draft head on the device";
            return false;
        }
        if (thr_ != nullptr) ggml_backend_tensor_set(thr_, &min_p_, 0, sizeof(min_p_));
        ggml_backend_tensor_set(w_, rows.data(), 0, rows.size());
        if (hc > 1) {
            ggml_backend_tensor_set(wn, hc_norm.data(), 0, hc_norm.size());
            ggml_backend_tensor_set(wd, hc_down.data(), 0, hc_down.size());
            ggml_backend_tensor_set(wu, hc_up.data(), 0, hc_up.size());
        }
        logits_.resize(ids_.size());
        n_embd_ = n_in;
        return true;
    }

    size_t rows() const { return ids_.size(); }

    // whether the graph carries the device min-p predicate (ARCINT_MTP_MIN_P_DEV
    // can only decide the stop on the card when it does: the floor, the
    // ARGMAX/GET_ROWS switch, and a backend that serves RELU/SUB)
    bool has_below() const { return below_ != nullptr; }

    // the head's row buffer on the card: allocated by ggml_backend_alloc_ctx_tensors, so it
    // is not in llama_get_memory_breakdown and the spill guard counts it separately
    size_t device_bytes() const { return buf_ != nullptr ? ggml_backend_buffer_get_size(buf_) : 0; }

    // `name` in `gguf` or, for a split GGUF (split.count > 1, shards named
    // <prefix>-0000k-of-0000N.gguf), in the shard that holds it; `g` stays
    // open for the caller to free
    static bool find_tensor(const std::string& gguf, const char* name, std::string& file, gguf_context*& g,
                            int64_t& ti, std::string& err) {
        gguf_init_params gp{ /*no_alloc=*/true, /*ctx=*/nullptr };
        g = gguf_init_from_file(gguf.c_str(), gp);
        if (g == nullptr) {
            err = "cannot open " + gguf;
            return false;
        }
        file = gguf;
        ti   = gguf_find_tensor(g, name);
        if (ti >= 0) return true;
        const int64_t kc = gguf_find_key(g, "split.count");
        const int     n  = kc >= 0 && gguf_get_kv_type(g, kc) == GGUF_TYPE_UINT16 ? static_cast<int>(gguf_get_val_u16(g, kc)) : 1;
        gguf_free(g);
        g = nullptr;
        const std::string tag = "-00001-of-";
        const size_t      at  = gguf.rfind(tag);
        if (n <= 1 || at == std::string::npos) {
            err = std::string("no ") + name + " in " + gguf + " (a model with tied embeddings has none)";
            return false;
        }
        for (int k = 2; k <= n; ++k) {
            char no[8];
            std::snprintf(no, sizeof no, "%05d", k);
            const std::string shard = gguf.substr(0, at + 1) + no + gguf.substr(at + 6);
            g = gguf_init_from_file(shard.c_str(), gp);
            if (g == nullptr) continue;
            ti = gguf_find_tensor(g, name);
            if (ti >= 0) {
                file = shard;
                return true;
            }
            gguf_free(g);
            g = nullptr;
        }
        err = std::string("no ") + name + " in the " + std::to_string(n) + " shards of " + gguf;
        return false;
    }

    // the tensor of `file` whose name ends with `suffix`: its type, its bytes,
    // and (2D) its row count in `ne1`; `ne0` checked when nonzero
    static bool read_suffix(const std::string& file, const char* suffix, size_t ne0, ggml_type& type,
                            std::vector<uint8_t>& data, int64_t* ne1, std::string& err) {
        ggml_context*    meta = nullptr;
        gguf_context*    g    = gguf_init_from_file(file.c_str(), gguf_init_params{ /*no_alloc=*/true, &meta });
        if (g == nullptr) {
            err = "cannot open " + file;
            return false;
        }
        const size_t ls = std::strlen(suffix);
        int64_t      ti = -1;
        for (int64_t i = 0; i < gguf_get_n_tensors(g) && ti < 0; ++i) {
            const char*  nm = gguf_get_tensor_name(g, i);
            const size_t ln = std::strlen(nm);
            if (ln >= ls && std::strcmp(nm + ln - ls, suffix) == 0) ti = i;
        }
        bool ok = ti >= 0;
        if (!ok) err = std::string("no *") + suffix + " in " + file;
        if (ok) {
            const ggml_tensor* t = ggml_get_tensor(meta, gguf_get_tensor_name(g, ti));
            type = gguf_get_tensor_type(g, ti);
            if (ne0 != 0 && static_cast<size_t>(t->ne[0]) != ne0) {
                err = std::string(suffix) + ": " + std::to_string(t->ne[0]) + " columns, " + std::to_string(ne0) + " expected";
                ok  = false;
            }
            if (ne1 != nullptr) *ne1 = t->ne[1];
        }
        if (ok) {
            const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti);
            data.resize(gguf_get_tensor_size(g, ti));
            const int fd = ::open(file.c_str(), O_RDONLY);
            ok = fd >= 0 && ::pread(fd, data.data(), data.size(), static_cast<off_t>(off)) == static_cast<ssize_t>(data.size());
            if (fd >= 0) ::close(fd);
            if (!ok) err = std::string("short read of *") + suffix + " from " + file;
        }
        gguf_free(g);
        if (meta != nullptr) ggml_free(meta);
        return ok;
    }

    // the token the head input `h` drafts, -1 when the device refuses; with
    // `prob`, its probability over the subset's rows; with `below`, whether
    // the device's predicate put that probability below the floor (only
    // when the graph built one: has_below())
    int pick(const float* h, float* prob = nullptr, bool* below = nullptr) {
        ggml_backend_tensor_set(h_, h, 0, static_cast<size_t>(n_embd_) * sizeof(float));
        if (ggml_backend_graph_compute(be_, gf_) != GGML_STATUS_SUCCESS) return -1;
        if (argmax_dev_) {
            int32_t best = -1;
            ggml_backend_tensor_get(arg_, &best, 0, sizeof(best));
            if (best < 0 || static_cast<size_t>(best) >= ids_.size()) return -1;
            if (prob != nullptr) ggml_backend_tensor_get(prob_, prob, 0, sizeof(float));
            if (below != nullptr && below_ != nullptr) {
                float b = 0.0f;
                ggml_backend_tensor_get(below_, &b, 0, sizeof(float));
                *below = b != 0.0f;
            }
            return ids_[static_cast<size_t>(best)];
        }
        ggml_backend_tensor_get(out_, logits_.data(), 0, logits_.size() * sizeof(float));
        const size_t i = static_cast<size_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
        if (prob != nullptr) *prob = top_prob(logits_.data(), logits_.size(), logits_[i]);
        return ids_[i];
    }

    // the softmax probability of the largest logit `lmax`, for a threshold
    // test: terms below lmax - 16 (under 1.2e-7 each) are left out, the rest
    // summed in float (a double exp over 248,320 logits took ~0.8 ms a draft)
    static float top_prob(const float* l, size_t n, float lmax) {
        const float cut = lmax - 16.0f;
        float sum = 0.0f;
        for (size_t i = 0; i < n; ++i)
            if (l[i] > cut) sum += std::exp(l[i] - lmax);
        return 1.0f / sum;
    }

private:
    std::vector<int32_t>  ids_;
    std::vector<float>    logits_;
    ggml_backend_t        be_   = nullptr;
    ggml_context*         ctx_  = nullptr;
    ggml_backend_buffer_t buf_  = nullptr;
    ggml_tensor*          w_    = nullptr;
    ggml_tensor*          h_    = nullptr;
    ggml_tensor*          out_  = nullptr;
    ggml_tensor*          arg_  = nullptr;   // ARCINT_DRAFT_HEAD_ARGMAX_DEV: [1] the subset's argmax
    ggml_tensor*          prob_ = nullptr;   // and its softmax probability
    ggml_tensor*          thr_  = nullptr;   // ARCINT_MTP_MIN_P_DEV: [1] the min-p floor
    ggml_tensor*          below_ = nullptr;  // and [1]: relu(floor - prob_), nonzero exactly below the floor
    float                 min_p_ = 0.0f;
    bool                  argmax_dev_ = false;
    ggml_cgraph*          gf_   = nullptr;
    int                   n_embd_ = 0;
};

class LlamaMtp final : public LlamaSpec {
public:
    LlamaMtp(llama_model* model, llama_context* ctx_tgt, int n_draft, int n_seq, int n_batch, int n_ubatch,
             int threads, const std::string& gguf, const std::string& vocab, double min_p, bool cost_policy,
             const std::string& cost_seed, ggml_type type_k, ggml_type type_v, bool kv_unified,
             uint32_t n_kv_reserve, const std::string& rows_gguf, std::string& err)
        : ctx_tgt_(ctx_tgt), n_draft_(n_draft), min_p_(static_cast<float>(min_p)) {
        const int n_heads = llama_model_n_layer_nextn(model);
        if (n_heads <= 0) {
            err = "the GGUF has no MTP layer";
            return;
        }
        if (n_heads != 1) {
            err = log_heads(n_heads);
            return;
        }
        n_embd_  = llama_model_n_embd_out(model);
        n_vocab_ = llama_vocab_n_tokens(llama_model_get_vocab(model));
        // an MTP-only file (--llama-mtp-gguf) must take the target's rows and
        // speak its vocabulary (llama.cpp asserts the same, common/speculative.cpp)
        const llama_model* tgt = llama_get_model(ctx_tgt);
        if (n_embd_ != llama_model_n_embd_out(tgt) ||
            n_vocab_ != llama_vocab_n_tokens(llama_model_get_vocab(tgt))) {
            err = log::format("the MTP layer (rows %d, vocabulary %d) does not match the model (rows %d, vocabulary %d)",
                              n_embd_, n_vocab_, llama_model_n_embd_out(tgt),
                              llama_vocab_n_tokens(llama_model_get_vocab(tgt)));
            return;
        }
        llama_context_params cp = llama_context_default_params();
        cp.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_ctx           = llama_n_ctx(ctx_tgt);
        // the target's stream layout: with named lanes one pool of n_ctx that
        // any sequence reaches (else a sequence's stream would be n_ctx /
        // n_seq, under the agent lane's cap). llama.cpp's own draft context
        // takes the target's kv_unified with the rest of its params
        // (common/speculative.cpp at the pin). The MTP context of a qwen35 /
        // qwen4exp model keeps its own cache: llama.cpp drops ctx_other for
        // these architectures (llama-context.cpp:145-163), so the source-size
        // override of llama-kv-cache.cpp:92-97 does not apply
        cp.kv_unified      = kv_unified;
        // a prompt batch, the rows a verify left pending before it (up to
        // n_draft + 1: a follow-up turn continues where the last verify
        // stopped), and a sequence's first (zero-row) entry
        cp.n_batch         = static_cast<uint32_t>(n_batch + n_draft + 2);
        // the compute buffer follows the ubatch: a prompt's catch-up is the only
        // large batch, and one MTP layer runs it in 512-row ubatches about as
        // fast (Flash-Next: 774 MiB of buffer at the target's 2,048, on the card
        // the expert slots compete for)
        cp.n_ubatch        = static_cast<uint32_t>(std::min(n_ubatch, 512));
        // the target's budget of ubatch tokens x cells, over this context's smaller ubatch
        cp.n_kv_reserve    = n_kv_reserve == 0 ? 0 : static_cast<uint32_t>((uint64_t) n_kv_reserve * n_ubatch / cp.n_ubatch);
        cp.n_seq_max       = static_cast<uint32_t>(n_seq);
        cp.n_rs_seq        = 0;
        cp.n_outputs_max_per_seq = 1;   // one drafted token a step
        cp.n_outputs_max         = static_cast<uint32_t>(n_seq);
        cp.ctx_other       = ctx_tgt;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.type_k          = type_k;   // the target's cache types (--llama-kv)
        cp.type_v          = type_v;
        cp.n_threads       = threads;
        cp.n_threads_batch = threads;
        ctx_dft_           = llama_init_from_model(model, cp);
        if (ctx_dft_ == nullptr) {
            err = "llama.cpp could not create the MTP draft context";
            return;
        }
        if (kv_unified && llama_n_ctx(ctx_dft_) != llama_n_ctx(ctx_tgt)) {
            err = log::format("the MTP draft context holds %u tokens, the target %u", llama_n_ctx(ctx_dft_),
                              llama_n_ctx(ctx_tgt));
            return;
        }
        if (!vocab.empty()) {
            head_ = std::make_unique<DraftHead>();
            if (!head_->init(gguf, rows_gguf, vocab, n_embd_, llama_model_n_embd(model), n_vocab_, min_p_, err)) return;
        }
        // ARCINT_MTP_MIN_P_DEV: the min-p stop decided by the head's graph (the device predicate on
        // prob_), not by the host comparison. Off by default; ARCINT_MTP_MIN_P_DEV_CHECK turns it on
        // and compares the predicate against the host rule on the same prob_ readback, tolerance 0.
        // It needs the head's graph to carry the predicate (ARCINT_DRAFT_HEAD_ARGMAX_DEV and a backend
        // that serves RELU/SUB, a floor above 0); without one the host stop stays and the refusal is named.
        {
            const char* e = std::getenv("ARCINT_MTP_MIN_P_DEV");
            min_p_dev_ = e != nullptr && std::atoi(e) != 0;
            const char* chk = std::getenv("ARCINT_MTP_MIN_P_DEV_CHECK");
            min_p_dev_check_ = chk != nullptr && std::atoi(chk) != 0;
            if (min_p_dev_check_) min_p_dev_ = true;
        }
        if (min_p_dev_ && min_p_ > 0.0f && !head_) {
            log::warn("mtp", "ARCINT_MTP_MIN_P_DEV needs --llama-mtp-vocab: without the draft head the min-p stop stays on the host (llama_get_logits_ith row)");
        } else if (min_p_dev_ && min_p_ > 0.0f && head_ && !head_->has_below()) {
            log::warn("mtp", "ARCINT_MTP_MIN_P_DEV: the head's graph has no device min-p predicate (ARCINT_DRAFT_HEAD_ARGMAX_DEV off, a floor of 0, or the backend does not serve RELU/SUB); the min-p stop stays on the host");
        }
        // ARCINT_MTP_CAPTURE (exec/mtp_capture.h): the target's and the head's rows at every
        // prompt position. It needs the unmasked MTP context, which only the draft vocabulary gives.
        if (mtp_capture_on()) {
            if (!head_) {
                err = "ARCINT_MTP_CAPTURE needs --llama-mtp-vocab: without the draft vocabulary the MTP context "
                      "masks its rows to the output tokens, so the head's row is not available at every position";
                return;
            }
            cap_ = std::make_unique<MtpCapture>();
            if (!cap_->open(mtp_capture_path(), n_embd_, err)) return;
            log::warn("mtp", "ARCINT_MTP_CAPTURE=%s: capturing the prompt rows, the 0067 skip is off and every "
                             "request starts on an empty lane; this is a measurement run, not a serving mode",
                      mtp_capture_path());
        }
        llama_set_embeddings_nextn(ctx_tgt, true, /*masked=*/false);   // a row for every token
        // rows for the output tokens; with the draft head, every token's (the
        // draft steps then request no logits)
        llama_set_embeddings_nextn(ctx_dft_, true, /*masked=*/head_ == nullptr);
        bt_ = llama_batch_ext_init(ctx_tgt);
        bd_ = llama_batch_ext_init(ctx_dft_);
        lanes_.resize(static_cast<size_t>(n_seq));
        // --llama-mtp-policy cost: one lane only (a shared step's lanes would
        // draft for each other and the rule's per-round outcome is one lane's
        // round); off otherwise, as the decision recorded in section 5.2.
        if (cost_policy && n_seq == 1) {
            policy_ = std::make_unique<DraftPolicy>();
            if (!cost_seed.empty() && !policy_->seed_from_text(cost_seed, err)) return;
        } else if (cost_policy) {
            log::warn("mtp", "named lanes: --llama-mtp-policy cost is off (one policy a lane, one lane a verify)");
        }
        zero_.assign(static_cast<size_t>(n_embd_), 0.0f);
        h_step_.resize(static_cast<size_t>(n_embd_));
    }

    ~LlamaMtp() override {
        if (bt_ != nullptr) llama_batch_ext_free(bt_);
        if (bd_ != nullptr) llama_batch_ext_free(bd_);
        if (ctx_dft_ != nullptr) llama_free(ctx_dft_);
    }

    bool ok() const { return bd_ != nullptr; }

    size_t head_rows() const { return head_ ? head_->rows() : 0; }

    llama_context* draft_context() const override { return ctx_dft_; }
    size_t draft_head_device_bytes() const override { return head_ ? head_->device_bytes() : 0; }

    int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) override {
        const SpecPart p{ seq, toks, n, pos, all_logits };
        return decode_multi(&p, 1);
    }

    int decode_multi(const SpecPart* parts, size_t n_parts) override {
        llama_batch_ext_clear(bt_);
        for (size_t k = 0; k < n_parts; ++k)
            for (size_t i = 0; i < parts[k].n; ++i)
                if (!add(bt_, parts[k].toks[i], parts[k].pos + i, parts[k].seq, parts[k].all_logits, nullptr)) return -1;
        const int r = llama_process(ctx_tgt_, LLAMA_PROCESS_TYPE_DECODE, bt_);
        if (r != 0) return r;
        // unmasked: a row for every token, in batch order (llama.cpp puts a
        // split batch's rows back in order, output_reorder)
        const float* h_all = llama_get_embeddings_nextn(ctx_tgt_);
        if (h_all == nullptr) return -1;

        clear_d();
        const size_t row_bytes = static_cast<size_t>(n_embd_) * sizeof(float);
        size_t       off       = 0;
        std::vector<CapturePart> cap;   // ARCINT_MTP_CAPTURE: the prompt chunks of this step
        for (size_t k = 0; k < n_parts; ++k) {
            const SpecPart& p     = parts[k];
            Lane&           ln    = lanes_[static_cast<size_t>(p.seq)];
            const float*    h_tgt = h_all + off * static_cast<size_t>(n_embd_);
            off += p.n;
            // the MTP context up to this part's first token: rows a previous
            // batch left pending, or, at a sequence's start, the reference's zero row
            // first_idx: the batch index of the entry at p.pos (token 0 of this part), -1 when the
            // MTP context already holds it
            int first_idx = -1;
            if (ln.pending > 0 && ln.base + static_cast<size_t>(ln.pending) == p.pos) {
                if (!add_pending(ln, p.toks[0], p.seq, false)) return -1;
                first_idx = nd_ - 1;
            } else {
                ln.pending = 0;
                if (ln.mtp_end == p.pos) {
                    if (!add(bd_, p.toks[0], p.pos, p.seq, false, zero_.data())) return -1;
                    first_idx = nd_ - 1;
                }
            }
            if (p.all_logits) {
                // a verify: which rows stand is known after the walk
                ln.rows.assign(h_tgt, h_tgt + p.n * static_cast<size_t>(n_embd_));
                ln.next.assign(p.toks + 1, p.toks + p.n);
                ln.base    = p.pos;
                ln.pending = static_cast<int>(p.n);
            } else {
                // a prompt: every row but the last is followed by a known token
                for (size_t i = 0; i + 1 < p.n; ++i)
                    if (!add(bd_, p.toks[i + 1], p.pos + i + 1, p.seq, false, h_tgt + i * static_cast<size_t>(n_embd_)))
                        return -1;
                // entries p.pos .. p.pos + n - 1 sit at batch indices first_idx ..; their rows pair with
                // the target's rows h_tgt[0 .. n - 1] (both predict the token one position on)
                if (cap_ && first_idx >= 0) cap.push_back(CapturePart{ p.seq, p.pos, p.toks, p.n, h_tgt, first_idx });
                else if (cap_) log::warn("mtp", "ARCINT_MTP_CAPTURE: lane %d chunk at %zu: the MTP context already holds its first entry, not captured", p.seq, p.pos);
                ln.rows.resize(static_cast<size_t>(n_embd_));
                std::memcpy(ln.rows.data(), h_tgt + (p.n - 1) * static_cast<size_t>(n_embd_), row_bytes);
                ln.next.clear();
                ln.base    = p.pos + p.n - 1;
                ln.pending = 1;
            }
        }
        if (nd_ > 0) {
            // with the draft head the MTP context returns a row for every entry; these
            // entries (a prompt's catch-up, a verify's pending rows) are never read, so the
            // rows stay on the device (patch 0067; a prompt of 41k rows copied 335 MB)
            // (ARCINT_MTP_CAPTURE holds the skip off: the head's rows are what it records)
            const bool skip = head_ && !cap_;
            if (skip) llama_set_embeddings_nextn_skip(ctx_dft_, true);
            const FtracePhase ftp(GGML_FTRACE_PHASE_MTP);
            const int rd = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);
            if (skip) llama_set_embeddings_nextn_skip(ctx_dft_, false);
            if (rd != 0) return rd;
            if (!capture_parts(cap)) return -1;
        }
        for (size_t k = 0; k < n_parts; ++k) {
            Lane& ln   = lanes_[static_cast<size_t>(parts[k].seq)];
            ln.mtp_end = std::max(ln.mtp_end, parts[k].pos + (parts[k].all_logits ? 1 : parts[k].n));
        }
        return 0;
    }

    std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) override {
        std::vector<int> out;
        DraftPart        p{ seq, id_last, pos0, n_max, &out };
        draft_multi(&p, 1);
        return out;
    }

    void draft_multi(DraftPart* parts, size_t n_parts) override {
        // per part: its draft budget, its batch index in the current step, its
        // carried row, whether it is still drafting, its pending count before
        struct St {
            int                n = 0, idx = -1, pending = 0;
            bool               on = false;
            bool               record = false;   // ARCINT_MTP_TRACE or the policy: keep the chain's probabilities
            bool               want_p = false;   // min-p, the trace or the policy asks for them
            bool               floor_stopped = false;   // min-p cut the chain (the trace records that draft)
            PolicyChain        chain;                   // --llama-mtp-policy cost: this round's E/cost state
            std::vector<float> row;
        };
        std::vector<St> st(n_parts);
        const bool      out_logits = head_ == nullptr;
        // the policy's context bucket of this round's first row (one part when
        // it is on: n_seq == 1)
        if (policy_) policy_->set_context(static_cast<long long>(parts[0].pos0));
        clear_d();
        bool any = false;
        for (size_t k = 0; k < n_parts; ++k) {
            DraftPart& p  = parts[k];
            Lane&      ln = lanes_[static_cast<size_t>(p.seq)];
            p.out->clear();
            // ARCINT_MTP_TRACE (exec/mtp_trace.h): the chain's probabilities, kept
            // drafts then the floor's stopping draft; `record` is what makes the
            // head compute one at min-p 0. Null or off: nothing extra computed.
            st[k].record = p.probs != nullptr && (mtp_trace_on() || policy_ != nullptr);
            if (st[k].record) p.probs->clear();
            st[k].want_p = min_p_ > 0.0f || st[k].record;
            st[k].n = std::min(p.n_max, n_draft_);
            if (st[k].n <= 0 || ln.pending <= 0 || ln.base + static_cast<size_t>(ln.pending) != p.pos0) continue;
            // the pending rows with what followed them; the last one's output is draft 0
            // (kept if the MTP context refuses it: the verify's decode writes them)
            st[k].pending = ln.pending;
            if (!add_pending(ln, p.id_last, p.seq, out_logits)) {
                // its rows may already be in the shared batch: no drafts this step
                // for any lane, every lane's pending rows as they were
                ln.pending = st[k].pending;
                for (size_t j = 0; j < k; ++j)
                    if (st[j].on) lanes_[static_cast<size_t>(parts[j].seq)].pending = st[j].pending;
                clear_d();
                return;
            }
            st[k].idx = nd_ - 1;
            st[k].on  = true;
            any       = true;
        }
        for (int i = 0; any; ++i) {
            if (i > 0) {
                clear_d();
                any = false;
                for (size_t k = 0; k < n_parts; ++k) {
                    if (!st[k].on) continue;
                    if (i >= st[k].n || !add(bd_, parts[k].out->back(), parts[k].pos0 + static_cast<size_t>(i), parts[k].seq,
                                             out_logits, st[k].row.data())) {
                        st[k].on = false;
                        continue;
                    }
                    st[k].idx = nd_ - 1;
                    any       = true;
                }
                if (!any) break;
            }
            const FtracePhase ftp(GGML_FTRACE_PHASE_MTP);
            if (llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_) != 0) {
                if (i == 0)
                    for (size_t k = 0; k < n_parts; ++k)
                        if (st[k].on) lanes_[static_cast<size_t>(parts[k].seq)].pending = st[k].pending;
                break;
            }
            any = false;
            for (size_t k = 0; k < n_parts; ++k) {
                if (!st[k].on) continue;
                if (i == 0) lanes_[static_cast<size_t>(parts[k].seq)].mtp_end = parts[k].pos0 + 1;
                int          tok   = -1;
                float        prob  = 1.0f;
                bool         below = false;   // ARCINT_MTP_MIN_P_DEV: the graph's predicate on prob
                const float* h     = nullptr;
                // the device stop is only available with the head's predicate; a head-less MTP
                // (or a graph without one) keeps the host comparison below. With the device stop
                // the probability is read only for what still needs it (the trace, the policy, or
                // the check): the stop itself is the graph's margin.
                const bool dev_stop = min_p_dev_ && head_ && head_->has_below();
                if (head_) {
                    h = llama_get_embeddings_nextn_ith(ctx_dft_, st[k].idx);   // unmasked: the batch index
                    const bool need_prob =
                        st[k].want_p && (!dev_stop || st[k].record || policy_ != nullptr || min_p_dev_check_);
                    tok = h != nullptr ? head_->pick(h, need_prob ? &prob : nullptr, dev_stop ? &below : nullptr) : -1;
                    if (min_p_dev_check_ && dev_stop && tok >= 0) {
                        ++min_p_dev_compared_;
                        if (below != draft_below_floor(prob, min_p_)) ++min_p_dev_mismatches_;
                    }
                } else {
                    const float* l = llama_get_logits_ith(ctx_dft_, st[k].idx);
                    h   = llama_get_embeddings_nextn_ith(ctx_dft_, st[k].idx);
                    tok = l != nullptr ? static_cast<int>(std::max_element(l, l + n_vocab_) - l) : -1;
                    if (tok >= 0 && st[k].want_p) prob = DraftHead::top_prob(l, static_cast<size_t>(n_vocab_), l[tok]);
                }
                // Strata's spec-min-p (src/core/mtp.cpp:804): the chain goes on while
                // the drafts are likely enough to be verified; one below stays out.
                // The trace records that stopping draft's probability too: the replay
                // needs it to price the width the floor refused to verify.
                if (h == nullptr || tok < 0) {
                    st[k].on = false;
                    continue;
                }
                // the min-p floor stays a floor over the policy (the reference's
                // cost arm has none; section 7.1): a draft below it is never
                // verified, the policy sees the chain stop there. With
                // ARCINT_MTP_MIN_P_DEV the decision is the graph's predicate;
                // otherwise the host comparison on the probability the head
                // (or the full row) produced.
                if (dev_stop ? below : prob < min_p_) {
                    if (st[k].record) parts[k].probs->push_back(prob);
                    st[k].floor_stopped = true;
                    st[k].on            = false;
                    continue;
                }
                parts[k].out->push_back(tok);
                if (st[k].record) parts[k].probs->push_back(prob);
                st[k].row.assign(h, h + n_embd_);
                // the fixed ceiling continues every draft; the policy decides
                // whether another draft could beat its best width, and the
                // verify is then truncated to that width below.
                bool go = true;
                if (policy_) {
                    const int cap = std::max(1, std::min(parts[k].n_max + 1, DraftPolicy::kMaxT));
                    go            = policy_->keep_draft(st[k].chain, i, prob, cap);
                }
                any = go;
                if (!go) st[k].on = false;
            }
        }
        if (min_p_dev_check_)
            log::warn("mtp", "MTP-MIN-P-CHECK: device stop compared=%llu mismatches=%llu (tolerance 0)",
                      static_cast<unsigned long long>(min_p_dev_compared_),
                      static_cast<unsigned long long>(min_p_dev_mismatches_));
        // --llama-mtp-policy cost: the verify is the policy's width, not the
        // drafted chain (section 5.2). Truncate each part's drafts to
        // best_rows - 1 and the probability list to the verified drafts (the
        // floor's stopping draft stays the list's last, as the trace's shape
        // says). The drafts past the width were made for the look-ahead; the
        // MTP rows they used are cut by the caller's rollback.
        if (policy_) {
            for (size_t k = 0; k < n_parts; ++k) {
                if (!st[k].record || parts[k].probs == nullptr) continue;
                const int kept =
                    std::max(0, std::min(st[k].chain.best_rows - 1, static_cast<int>(parts[k].out->size())));
                parts[k].out->resize(static_cast<size_t>(kept));
                std::vector<float> keep(parts[k].probs->begin(),
                                        parts[k].probs->begin() + std::min(static_cast<size_t>(kept),
                                                                          parts[k].probs->size()));
                if (st[k].floor_stopped && static_cast<int>(parts[k].probs->size()) > kept)
                    keep.push_back(parts[k].probs->back());
                *parts[k].probs = std::move(keep);
            }
        }
        // the drafts leave; the entry of pos0 (id_last, a target row) stays
        for (size_t k = 0; k < n_parts; ++k)
            if (st[k].idx >= 0)
                llama_memory_seq_rm(llama_get_memory(ctx_dft_), parts[k].seq, static_cast<llama_pos>(parts[k].pos0 + 1), -1);
    }

    // as the reference starts a sequence: the next entry takes a zero row
    void reset(int seq) override {
        Lane& ln   = lanes_[static_cast<size_t>(seq)];
        ln.pending = 0;
    }

    // a verify of n rows kept a + 1 of them: rows 0..a stand, row a followed
    // by the token the walk drew
    void accept(int seq, int n_accepted) override {
        Lane& ln = lanes_[static_cast<size_t>(seq)];
        if (ln.pending <= 0) return;
        trace_accept(static_cast<int>(ln.base), ln.pending, n_accepted);
        ln.pending = std::min(std::max(n_accepted, 0) + 1, ln.pending);
    }

    bool seq_rm(int seq, size_t from) override {
        Lane&          ln = lanes_[static_cast<size_t>(seq)];
        llama_memory_t mt = llama_get_memory(ctx_tgt_);
        llama_memory_t md = llama_get_memory(ctx_dft_);
        if (!llama_memory_seq_rm(mt, seq, static_cast<llama_pos>(from), -1)) {
            llama_memory_seq_rm(mt, seq, -1, -1);
            llama_memory_seq_rm(md, seq, -1, -1);
            ln.mtp_end = 0;
            reset(seq);
            return false;
        }
        llama_memory_seq_rm(md, seq, static_cast<llama_pos>(from), -1);
        ln.mtp_end = std::min(ln.mtp_end, from);
        // pending rows up to the cut stay: the next decode writes them, the
        // last with its own first token; a cut at or before their first row
        // leaves that position to the zero row, as a sequence start
        if (ln.pending > 0 && ln.base + static_cast<size_t>(ln.pending) > from) {
            if (from <= ln.base) reset(seq);
            else ln.pending = static_cast<int>(from - ln.base);
        }
        return true;
    }

    Bytes carried_state(int seq, size_t n) override {
        const Lane& ln = lanes_[static_cast<size_t>(seq)];
        if (ln.pending <= 0 || ln.base + static_cast<size_t>(ln.pending) != n) return {};
        const float* at = ln.rows.data() + static_cast<size_t>(ln.pending - 1) * static_cast<size_t>(n_embd_);
        return spec_state_pack(SpecStateKind::MtpRow, n, at, static_cast<size_t>(n_embd_) * sizeof(float));
    }

    bool set_kv_windows(const uint32_t* n_cells, int n) override {
        return llama_memory_seq_windows(llama_get_memory(ctx_dft_), n_cells, n);
    }

    // --llama-mtp-policy cost: the step loop reports a round's outcome here
    // after the verify and the rollback (section 5.2). The cost's time is the
    // round's start to the report, which excludes the next round's setup; the
    // trace's start-to-start measured that gap at 0.6 % (7.6).
    bool mtp_policy_on() const override { return policy_ != nullptr; }
    void mtp_observe(int seq, const std::vector<float>& probs, int drafted, int accepted, int rows, double ms,
                     size_t pos) override {
        (void) seq;
        (void) drafted;
        if (!policy_) return;
        policy_->set_context(static_cast<long long>(pos));
        policy_->observe_round(rows, accepted, ms);
        const int n = std::max(0, std::min(rows - 1, static_cast<int>(probs.size())));
        policy_->observe_probs(probs.data(), n, accepted);
    }
    std::string mtp_cost_table() const override { return policy_ ? policy_->cost_table_text() : std::string(); }

    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        SpecStateView v;
        if (n == 0 || !spec_state_view(state, SpecStateKind::MtpRow, n, v) ||
            v.size != static_cast<size_t>(n_embd_) * sizeof(float))
            return;
        Lane& ln = lanes_[static_cast<size_t>(seq)];
        ln.rows.resize(static_cast<size_t>(n_embd_));
        std::memcpy(ln.rows.data(), v.data, v.size);
        ln.next.clear();
        ln.base    = n - 1;
        ln.pending = 1;
    }

private:
    // per sequence: target rows waiting for the tokens that follow them --
    // row i of position base + i, followed by next[i] (the last by the token
    // the caller supplies); mtp_end: the first position the MTP context lacks
    struct Lane {
        std::vector<float> rows;
        std::vector<int>   next;
        size_t             base    = 0;
        int                pending = 0;
        size_t             mtp_end = 0;
    };

    // a prompt chunk the capture records: lane, first position, tokens, the target's rows, the
    // batch index of the MTP entry at the first position
    struct CapturePart {
        int          seq;
        size_t       pos0;
        const int*   toks;
        size_t       n;
        const float* h;
        int          first_idx;
    };

    // ARCINT_MTP_CAPTURE: each chunk's head rows (the MTP context's unmasked rows, by batch index)
    // next to the target's, appended in order. Loud on a failure: a capture with a hole is worse
    // than none, so the request fails.
    bool capture_parts(const std::vector<CapturePart>& cap) {
        if (!cap_) return true;
        std::vector<float> z;
        for (const CapturePart& c : cap) {
            z.resize(c.n * static_cast<size_t>(n_embd_));
            for (size_t j = 0; j < c.n; ++j) {
                const float* r = llama_get_embeddings_nextn_ith(ctx_dft_, c.first_idx + static_cast<int>(j));
                if (r == nullptr) {
                    log::error("mtp", "ARCINT_MTP_CAPTURE: no head row at lane %d position %zu", c.seq, c.pos0 + j);
                    return false;
                }
                std::memcpy(z.data() + j * static_cast<size_t>(n_embd_), r, static_cast<size_t>(n_embd_) * sizeof(float));
            }
            if (!cap_->append(c.seq, c.pos0, c.toks, c.n, c.h, z.data())) {
                log::error("mtp", "ARCINT_MTP_CAPTURE: a write failed (lane %d, position %zu)", c.seq, c.pos0);
                return false;
            }
        }
        return true;
    }

    static std::string log_heads(int n) {
        return "the GGUF has " + std::to_string(n) + " MTP layers; --llama-mtp drives a single-head MTP (qwen35, qwen35moe)";
    }

    // the pending rows into bd_: row i at base + i + 1 with next[i], the last
    // with `tok` (callers check that base + pending is its position); `out`:
    // logits for the last
    bool add_pending(Lane& ln, int tok, int seq, bool out) {
        for (int i = 0; i < ln.pending; ++i) {
            const bool last = i + 1 == ln.pending;
            if (!add(bd_, last ? tok : ln.next[static_cast<size_t>(i)], ln.base + static_cast<size_t>(i) + 1, seq,
                     out && last, ln.rows.data() + static_cast<size_t>(i) * static_cast<size_t>(n_embd_)))
                return false;
        }
        ln.pending = 0;
        return true;
    }

    void clear_d() {
        llama_batch_ext_clear(bd_);
        nd_ = 0;
    }

    // a token entry, as common_batch renders one (common/common.cpp)
    bool add(llama_batch_ext* b, int tok, size_t pos, int seq, bool out, const float* row) {
        const int32_t idx = llama_batch_ext_add_token(b, seq, tok);
        if (idx < 0) return false;
        if (b == bd_) ++nd_;
        const llama_pos p = static_cast<llama_pos>(pos);
        llama_batch_ext_set_pos(b, idx, &p);
        // the target's hidden state rides as the token's state embedding (llama.cpp 3e4dfa8: the token
        // embedding slot takes the model's own input width only; set_embd_state is what common_batch uses)
        if (row != nullptr && !llama_batch_ext_set_embd_state(b, idx, llama_embd{ row, 1, static_cast<size_t>(n_embd_) }))
            return false;
        if (out) llama_batch_ext_set_output_logits(b, idx, true);
        return true;
    }

    llama_context*     ctx_tgt_ = nullptr;
    llama_context*     ctx_dft_ = nullptr;
    llama_batch_ext*   bt_      = nullptr;
    llama_batch_ext*   bd_      = nullptr;
    int                n_draft_ = 0;
    float              min_p_   = 0.0f;
    bool               min_p_dev_ = false;        // ARCINT_MTP_MIN_P_DEV: the stop is the graph's predicate
    bool               min_p_dev_check_ = false;  // ARCINT_MTP_MIN_P_DEV_CHECK: compare it, tolerance 0
    uint64_t           min_p_dev_compared_ = 0;
    uint64_t           min_p_dev_mismatches_ = 0;
    std::unique_ptr<DraftPolicy> policy_;   // --llama-mtp-policy cost, one lane
    int                n_embd_  = 0;
    int                n_vocab_ = 0;
    int                nd_      = 0;   // entries in bd_
    std::unique_ptr<DraftHead> head_;
    std::unique_ptr<MtpCapture> cap_;   // ARCINT_MTP_CAPTURE, null unless set
    std::vector<Lane>  lanes_;
    std::vector<float> zero_;
    std::vector<float> h_step_;
};

}  // namespace

std::unique_ptr<LlamaSpec> make_llama_mtp(llama_model* model, llama_context* ctx_tgt, int n_draft, int n_seq,
                                          int n_batch, int n_ubatch, int threads, const std::string& gguf,
                                          const std::string& vocab, double min_p, bool cost_policy,
                                          const std::string& cost_seed, ggml_type type_k, ggml_type type_v,
                                          bool kv_unified, uint32_t n_kv_reserve, const std::string& rows_gguf,
                                          std::string& err) {
    auto s = std::make_unique<LlamaMtp>(model, ctx_tgt, n_draft, n_seq, n_batch, n_ubatch, threads, gguf, vocab,
                                        min_p, cost_policy, cost_seed, type_k, type_v, kv_unified, n_kv_reserve,
                                        rows_gguf, err);
    if (!s->ok() || !err.empty()) return nullptr;
    if (s->head_rows() > 0) log::info("mtp", "draft head: %zu token rows", s->head_rows());
    return s;
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
