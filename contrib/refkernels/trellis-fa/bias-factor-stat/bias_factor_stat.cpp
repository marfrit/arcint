// bias_factor_stat.cpp — the driver: the self-test first, the model run below it.
//
// The self-test builds three synthetic layers from one generator and checks the
// arithmetic and the verdict; it needs no model and no file. The model run loads the
// unit's GGUF on the CPU backend, decodes one batch of 1,024 tokens, takes every
// layer's Rcur from the graph's evaluation callback and reads every layer's
// attn_rel_bias from the file.

#include "bias_factor_math.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

void print_columns() {
    std::printf("[bfs] columns: nats; glb rows scaled to position 262143; f16 = the candidate, "
                "res = main + residual, bf16 and drop15 = mutants, f64 = the control\n");
}

void print_layer_line(const bfs_layer & L) {
    std::printf("[bfs] layer %2d p %2d %s E %d scale %.4f | "
                "maxR %.6g maxB %.6g maxA %.6g | "
                "f16 max %.3e p999 %.3e rms %.3e | "
                "res max %.3e rms %.3e | "
                "bf16 max %.3e rms %.3e | "
                "drop15 max %.3e rms %.3e | "
                "f64 max %.3e\n",
                L.il, L.p, L.is_glb ? "glb" : "swa", L.extent, L.scale,
                L.maxR, L.maxB, L.maxA,
                L.max[bfs_cand_f16],    L.p999,               bfs_rms(L, bfs_cand_f16),
                L.max[bfs_cand_res],                          bfs_rms(L, bfs_cand_res),
                L.max[bfs_cand_bf16],                         bfs_rms(L, bfs_cand_bf16),
                L.max[bfs_cand_drop15],                       bfs_rms(L, bfs_cand_drop15),
                L.max[bfs_cand_f64]);
}

// ---------------------------------------------------------------------------------
// the self-test
// ---------------------------------------------------------------------------------

// one generator across all three sets: x = x * 6364136223846793005 + 1442695040888963407,
// value ((x >> 40) / 16777216 * 2 - 1) * amp as float. In each set R first, then B, in
// memory order.
uint64_t gen = 0x185F2u;

float gen_value(float amp) {
    gen = gen * 6364136223846793005ull + 1442695040888963407ull;
    const double u = (double) (gen >> 40) / 16777216.0;
    return (float) ((u * 2.0 - 1.0) * (double) amp);
}

void gen_set(std::vector<float> & R, std::vector<float> & B,
             int rows, int n_head, int extent, float amp) {
    R.assign((size_t) bfs_rank * n_head * rows, 0.0f);
    for (float & x : R) {
        x = gen_value(amp);
    }
    B.assign((size_t) bfs_rank * extent, 0.0f);
    for (float & x : B) {
        x = gen_value(amp);
    }
}

int run_selftest() {
    print_columns();

    // S1: swa, amplitude 1: f16 must hold the thresholds with a nonzero maximum, the
    // two mutants must be over, the control must be exactly 0.
    std::vector<float> R1, B1;
    gen_set(R1, B1, 64, 4, 1024, 1.0f);
    const bfs_layer L1 = bfs_layer_stat(1, 1, R1.data(), B1.data(), 4, 1024, 64, false, 0.0, 1.0, 1);
    print_layer_line(L1);
    bool ok1 = !bfs_over(L1, bfs_cand_f16) && L1.max[bfs_cand_f16] > 0.0 &&
               bfs_over(L1, bfs_cand_bf16) && bfs_over(L1, bfs_cand_drop15) &&
               L1.max[bfs_cand_f64] == 0.0;
    if (ok1) {
        std::printf("[bfs] selftest S1: OK\n");
    } else {
        std::string why;
        if (bfs_over(L1, bfs_cand_f16))        why += "f16 over a threshold; ";
        if (!(L1.max[bfs_cand_f16] > 0.0))    why += "f16 max is 0; ";
        if (!bfs_over(L1, bfs_cand_bf16))     why += "bf16 not over a threshold; ";
        if (!bfs_over(L1, bfs_cand_drop15))   why += "drop15 not over a threshold; ";
        if (L1.max[bfs_cand_f64] != 0.0)      why += "f64 control not 0; ";
        std::printf("[bfs] selftest S1: BROKEN %s\n", why.c_str());
    }

    // S2: glb, amplitude 0.1, alpha 0.5, floor 1: the row-0 scale is
    // 1 + 0.5 ln 262144 = 7.2383, and f16 must hold.
    std::vector<float> R2, B2;
    gen_set(R2, B2, 64, 4, 1024, 0.1f);
    const bfs_layer L2 = bfs_layer_stat(2, 2, R2.data(), B2.data(), 4, 1024, 64, true, 0.5, 1.0, 1);
    print_layer_line(L2);
    bool ok2 = std::fabs(L2.scale - 7.2383) <= 1e-4 && !bfs_over(L2, bfs_cand_f16);
    if (ok2) {
        std::printf("[bfs] selftest S2: OK\n");
    } else {
        std::string why;
        if (!(std::fabs(L2.scale - 7.2383) <= 1e-4)) why += "scale not 7.2383; ";
        if (bfs_over(L2, bfs_cand_f16))              why += "f16 over a threshold; ";
        std::printf("[bfs] selftest S2: BROKEN %s\n", why.c_str());
    }

    // S3: swa, amplitude 100000: a factor above 65504, the verdict must STOP.
    std::vector<float> R3, B3;
    gen_set(R3, B3, 64, 4, 1024, 100000.0f);
    const bfs_layer L3 = bfs_layer_stat(3, 3, R3.data(), B3.data(), 4, 1024, 64, false, 0.0, 1.0, 1);
    print_layer_line(L3);
    const bfs_verdict_result v3 = bfs_verdict({ L3 });
    bool ok3 = v3.code == 4;
    if (ok3) {
        std::printf("[bfs] selftest S3: OK\n");
    } else {
        std::printf("[bfs] selftest S3: BROKEN verdict code %d, not STOP\n", v3.code);
    }

    // the three rounding values: 1 + 2^-11 -> 1, 1 + 3*2^-11 -> 1 + 2^-9, 70000 -> 65504.
    const float rte_a = bfs_round_f16(1.0f + 0.00048828125f);
    const float rte_b = bfs_round_f16(1.0f + 0.00146484375f);
    const float rte_c = bfs_round_f16(70000.0f);
    const bool rte_ok = rte_a == 1.0f && rte_b == 1.0f + 0.001953125f && rte_c == 65504.0f;
    if (rte_ok) {
        std::printf("[bfs] selftest rte: OK\n");
    } else {
        std::string why;
        if (rte_a != 1.0f)                          why += "1 + 2^-11 not 1; ";
        if (rte_b != 1.0f + 0.001953125f)           why += "1 + 3*2^-11 not 1 + 2^-9; ";
        if (rte_c != 65504.0f)                      why += "70000 not 65504; ";
        std::printf("[bfs] selftest rte: BROKEN %s\n", why.c_str());
    }

    if (ok1 && ok2 && ok3 && rte_ok) {
        std::printf("[bfs] SELFTEST OK\n");
        return 0;
    }
    std::printf("[bfs] SELFTEST BROKEN\n");
    return 5;
}

// ---------------------------------------------------------------------------------
// the model run
// ---------------------------------------------------------------------------------

constexpr int  bfs_rows         = 1024;   // the batch's rows, one per token
constexpr int  bfs_n_ctx        = 2048;
constexpr int  bfs_default_thr  = 6;

// the graph names the layer's factor tensor Rcur-<il>; il is the cache slot.
bool bfs_rcur_slot(const char * name, int & il) {
    if (std::strncmp(name, "Rcur-", 5) != 0) {
        return false;
    }
    const char * s = name + 5;
    if (*s == '\0') {
        return false;
    }
    int v = 0;
    for (const char * c = s; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9') {
            return false;
        }
        v = v * 10 + (*c - '0');
        if (v > 100000) {
            return false;
        }
    }
    il = v;
    return true;
}

struct bfs_eval_state {
    std::map<int, std::vector<float>> rcur;
    std::map<int, int> takes;
    int n_head = -1;
    std::string error;
};

// the evaluation callback: ask true exactly for an Rcur-<digits> name; without ask,
// require F32 and ne [16, n_head, 1024, 1] and copy the tensor.
bool bfs_eval_cb(ggml_tensor * t, bool ask, void * ud) {
    bfs_eval_state & e = *static_cast<bfs_eval_state *>(ud);
    int il = -1;
    if (!bfs_rcur_slot(t->name, il)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (e.error.empty() &&
        (t->type != GGML_TYPE_F32 || t->ne[0] != bfs_rank || t->ne[1] < 1 ||
         t->ne[2] != bfs_rows || t->ne[3] != 1)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                "tensor %s: type %s, ne [%lld, %lld, %lld, %lld]; expected F32, ne [16, n_head, 1024, 1]",
                t->name, ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3]);
        e.error = buf;
        return true;
    }
    if (e.error.empty()) {
        if (e.n_head < 0) {
            e.n_head = (int) t->ne[1];
        } else if (e.n_head != (int) t->ne[1]) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                    "tensor %s: n_head %lld differs from %d on an earlier layer",
                    t->name, (long long) t->ne[1], e.n_head);
            e.error = buf;
            return true;
        }
        std::vector<float> & dst = e.rcur[il];
        dst.resize((size_t) bfs_rank * (size_t) t->ne[1] * (size_t) bfs_rows);
        ggml_backend_tensor_get(t, dst.data(), 0, dst.size() * sizeof(float));
        e.takes[il] += 1;
    }
    return true;
}

// the file's size, or -1.
long long bfs_file_size(const char * path) {
    std::FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        return -1;
    }
    std::fseek(f, 0, SEEK_END);
    const long long size = (long long) std::ftell(f);
    std::fclose(f);
    return size;
}

std::string bfs_basename(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

// a numeric key of the GGUF by its stored type: the four integer types accepted and
// converted; missing or another type is an error naming the key.
bool bfs_kv_int(const struct gguf_context * g, const std::string & key, long long & out, std::string & err) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        err = key + ": missing";
        return false;
    }
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: out = (long long) gguf_get_val_u32(g, id); return true;
        case GGUF_TYPE_INT32:  out = (long long) gguf_get_val_i32(g, id); return true;
        case GGUF_TYPE_UINT64: out = (long long) gguf_get_val_u64(g, id); return true;
        case GGUF_TYPE_INT64:  out = gguf_get_val_i64(g, id); return true;
        default:
            err = key + ": another type than UINT32, INT32, UINT64 or INT64";
            return false;
    }
}

// a real key: FLOAT32 or FLOAT64 accepted and converted.
bool bfs_kv_real(const struct gguf_context * g, const std::string & key, double & out, std::string & err) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        err = key + ": missing";
        return false;
    }
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_FLOAT32: out = (double) gguf_get_val_f32(g, id); return true;
        case GGUF_TYPE_FLOAT64: out = gguf_get_val_f64(g, id); return true;
        default:
            err = key + ": another type than FLOAT32 or FLOAT64";
            return false;
    }
}

struct bfs_hparams {
    std::string arch;
    int    block_count = 0;      // the physical layers
    std::vector<bool> swa;       // per physical layer: nonzero in the pattern
    bool   loop = false;
    int    core_start = 0;
    int    core_end = 0;
    int    n_passes = 0;
    int    n_slot = 0;           // the cache slots the graph visits
    int    relative = 0;
    int    extent = 0;
    int    window = 0;
    double clip = 0.0;
    double alpha = 0.0;
    double floor_len = 0.0;
};

// the physical layer a slot reads its weights from, exactly as the loop model maps it:
// il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start).
int bfs_layer_phys(int il, const bfs_hparams & h) {
    if (!h.loop || il < h.block_count) {
        return il;
    }
    return h.core_start + (il - h.block_count) % (h.core_end - h.core_start);
}

// read the file's header: architecture, the numeric hparams, the sliding-window pattern,
// the loop keys, and the slot count.
bool bfs_read_hparams(const struct gguf_context * g, bfs_hparams & h, std::string & err) {
    const int64_t aid = gguf_find_key(g, "general.architecture");
    if (aid < 0 || gguf_get_kv_type(g, aid) != GGUF_TYPE_STRING) {
        err = "general.architecture: missing or not a string";
        return false;
    }
    h.arch = gguf_get_val_str(g, aid);
    if (h.arch != "inkling2" && h.arch != "inkling2_loop") {
        err = "architecture " + h.arch + " is not inkling2 or inkling2_loop";
        return false;
    }
    h.loop = h.arch == "inkling2_loop";

    const std::string a = h.arch + ".";
    long long v = 0;
    if (!bfs_kv_int(g, a + "block_count", v, err))             return false;
    h.block_count = (int) v;
    if (!bfs_kv_int(g, a + "attention.relative_length", v, err)) return false;
    if (v != bfs_rank) {
        err = a + "attention.relative_length: " + std::to_string(v) + ", not 16";
        return false;
    }
    h.relative = (int) v;
    if (!bfs_kv_int(g, a + "attention.relative_extent", v, err)) return false;
    h.extent = (int) v;
    if (!bfs_kv_int(g, a + "attention.sliding_window", v, err))  return false;
    h.window = (int) v;
    if (!bfs_kv_int(g, a + "attention.log_scale_floor", v, err)) return false;
    h.floor_len = (double) v;
    if (!bfs_kv_real(g, a + "attention.relative_clip", h.clip, err))  return false;
    if (!bfs_kv_real(g, a + "attention.log_scale_alpha", h.alpha, err)) return false;

    // the sliding-window pattern: block_count elements, element il nonzero = swa.
    const std::string pk = a + "attention.sliding_window_pattern";
    const int64_t pid = gguf_find_key(g, pk.c_str());
    if (pid < 0 || gguf_get_kv_type(g, pid) != GGUF_TYPE_ARRAY) {
        err = pk + ": missing or not an array";
        return false;
    }
    const enum gguf_type at = gguf_get_arr_type(g, pid);
    const size_t n = gguf_get_arr_n(g, pid);
    if ((int) n != h.block_count) {
        err = pk + ": " + std::to_string(n) + " elements, block_count " + std::to_string(h.block_count);
        return false;
    }
    const void * data = gguf_get_arr_data(g, pid);
    h.swa.assign((size_t) h.block_count, false);
    switch (at) {
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_UINT8: {
            const uint8_t * p = static_cast<const uint8_t *>(data);
            for (int i = 0; i < h.block_count; ++i) {
                h.swa[i] = p[i] != 0;
            }
            break;
        }
        case GGUF_TYPE_INT32: {
            const int32_t * p = static_cast<const int32_t *>(data);
            for (int i = 0; i < h.block_count; ++i) {
                h.swa[i] = p[i] != 0;
            }
            break;
        }
        case GGUF_TYPE_UINT32: {
            const uint32_t * p = static_cast<const uint32_t *>(data);
            for (int i = 0; i < h.block_count; ++i) {
                h.swa[i] = p[i] != 0;
            }
            break;
        }
        default:
            err = pk + ": elements of a type other than BOOL, INT8, UINT8, INT32 or UINT32";
            return false;
    }

    if (h.loop) {
        if (!bfs_kv_int(g, a + "loop.start", v, err))     return false;
        h.core_start = (int) v;
        if (!bfs_kv_int(g, a + "loop.end", v, err))       return false;
        h.core_end = (int) v;
        if (!bfs_kv_int(g, a + "loop.count", v, err))     return false;
        h.n_passes = (int) v;
        if (h.core_start < 1 || h.core_start >= h.core_end || h.core_end > h.block_count || h.n_passes < 2) {
            err = a + "loop: invalid core [" + std::to_string(h.core_start) + ", " +
                  std::to_string(h.core_end) + ") with " + std::to_string(h.n_passes) +
                  " passes for " + std::to_string(h.block_count) + " layers";
            return false;
        }
        // the slots the model expands to: n_phys + (n_passes - 1) * (core_end - core_start).
        h.n_slot = h.block_count + (h.n_passes - 1) * (h.core_end - h.core_start);
    } else {
        h.n_slot = h.block_count;
    }
    return true;
}

// read one layer's bias tensor: blk.<p>.attn_rel_bias.weight, F32 [16, E], E >= 16,
// 16 * E * 4 bytes, its elements B[i, d] = float i + 16 * d.
bool bfs_read_bias(const struct gguf_context * g, const char * gguf_path, int p,
                   std::vector<float> & B, int & extent, std::string & err) {
    const std::string name = "blk." + std::to_string(p) + ".attn_rel_bias.weight";
    const int64_t ti = gguf_find_tensor(g, name.c_str());
    if (ti < 0) {
        err = name + ": missing";
        return false;
    }
    if (gguf_get_tensor_type(g, ti) != GGML_TYPE_F32) {
        err = name + ": type " + ggml_type_name(gguf_get_tensor_type(g, ti)) + ", not F32";
        return false;
    }
    const int64_t * ne = gguf_get_tensor_ne(g, ti);
    const size_t want = (size_t) bfs_rank * (size_t) ne[1] * sizeof(float);
    if (ne[0] != bfs_rank || ne[1] < bfs_rank || gguf_get_tensor_size(g, ti) != want) {
        err = name + ": ne [" + std::to_string(ne[0]) + ", " + std::to_string(ne[1]) +
              "], not F32 [16, E >= 16] with 16 * E * 4 bytes";
        return false;
    }
    extent = (int) ne[1];
    B.assign((size_t) bfs_rank * (size_t) extent, 0.0f);

    std::FILE * f = std::fopen(gguf_path, "rb");
    if (f == nullptr) {
        err = std::string(gguf_path) + ": cannot open";
        return false;
    }
    const long long off = (long long) gguf_get_data_offset(g) + (long long) gguf_get_tensor_offset(g, ti);
    const bool ok = std::fseek(f, (long) off, SEEK_SET) == 0 &&
                    std::fread(B.data(), sizeof(float), B.size(), f) == B.size();
    std::fclose(f);
    if (!ok) {
        err = name + ": cannot read " + std::to_string(B.size() * sizeof(float)) +
              " bytes at offset " + std::to_string(off);
        return false;
    }
    return true;
}

// the environment: the three switches of the registered CPU bases' block, each exactly 0.
bool bfs_env_ok(std::string & found) {
    const char * names[3] = { "GGML_OPENCL_DEPTH_MIX", "GGML_OPENCL_LOOP_CONTROL", "GGML_OPENCL_FA_PORT" };
    bool ok = true;
    found.clear();
    for (const char * nm : names) {
        const char * val = std::getenv(nm);
        if (val != nullptr && std::strcmp(val, "0") == 0) {
            continue;
        }
        ok = false;
        if (!found.empty()) {
            found += ", ";
        }
        found += std::string(nm) + "=" + (val == nullptr ? std::string("unset") : std::string(val));
    }
    return ok;
}

int run_model(const std::string & gguf_path, const std::string & text_path, int threads) {
    // 1. the environment, the first thing the run does.
    std::string found;
    if (!bfs_env_ok(found)) {
        std::fprintf(stderr,
                "REFUSED: bias_factor_stat runs only with GGML_OPENCL_DEPTH_MIX=0 "
                "GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0 (found %s)\n", found.c_str());
        return 3;
    }
    std::printf("[bfs] env: GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0\n");

    // 2. the CPU proof: every registered device is of type CPU.
    llama_backend_init();
    const size_t ndev = ggml_backend_dev_count();
    std::string devs;
    for (size_t i = 0; i < ndev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * nm = ggml_backend_dev_name(dev);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            std::fprintf(stderr, "REFUSED: a non-CPU device is registered: %s\n", nm);
            return 3;
        }
        if (!devs.empty()) {
            devs += ", ";
        }
        devs += nm;
    }
    std::printf("[bfs] devices: %zu registered, all CPU (%s); model: n_gpu_layers 0, "
                "no offload device, op_offload 0, offload_kqv 0\n", ndev, devs.c_str());

    // 3. the text file, read whole; fewer than 1,024 tokens later is an error.
    std::FILE * tf = std::fopen(text_path.c_str(), "rb");
    if (tf == nullptr) {
        std::fprintf(stderr, "bias_factor_stat: %s: cannot open\n", text_path.c_str());
        return 2;
    }
    std::string text;
    {
        char chunk[65536];
        size_t n;
        while ((n = std::fread(chunk, 1, sizeof(chunk), tf)) > 0) {
            text.append(chunk, n);
        }
        std::fclose(tf);
    }
    const long long text_size = bfs_file_size(text_path.c_str());

    // 4. the GGUF header, with a meta context and no tensor data allocated.
    struct ggml_context * meta = nullptr;
    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx = &meta;
    struct gguf_context * gguf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (gguf == nullptr) {
        std::fprintf(stderr, "bias_factor_stat: %s: cannot read the GGUF header\n", gguf_path.c_str());
        return 2;
    }
    bfs_hparams hp;
    std::string err;
    if (!bfs_read_hparams(gguf, hp, err)) {
        std::fprintf(stderr, "bias_factor_stat: %s\n", err.c_str());
        return 2;
    }

    // 5. every slot's bias, read once per physical layer, and the layer mapping's check.
    std::map<int, std::vector<float>> bias;
    std::map<int, int> bias_extent;
    std::vector<int> slot_p((size_t) hp.n_slot, 0);
    std::vector<bool>  slot_glb((size_t) hp.n_slot, false);
    std::set<int> distinct_p;
    for (int il = 0; il < hp.n_slot; ++il) {
        const int p = bfs_layer_phys(il, hp);
        slot_p[il]   = p;
        slot_glb[il] = !hp.swa[(size_t) p];
        distinct_p.insert(p);
        if (bias.find(p) == bias.end()) {
            std::vector<float> B;
            int e = 0;
            if (!bfs_read_bias(gguf, gguf_path.c_str(), p, B, e, err)) {
                std::fprintf(stderr, "bias_factor_stat: %s\n", err.c_str());
                gguf_free(gguf);
                return 2;
            }
            bias[p] = std::move(B);
            bias_extent[p] = e;
        }
    }
    if ((int) distinct_p.size() != hp.block_count) {
        std::fprintf(stderr,
                "bias_factor_stat: the %d slots cover %zu distinct physical layers, %d expected\n",
                hp.n_slot, distinct_p.size(), hp.block_count);
        gguf_free(gguf);
        return 2;
    }
    gguf_free(gguf);

    // 6. the model: no offload, a device list that is empty.
    const long long model_size = bfs_file_size(gguf_path.c_str());
    ggml_backend_dev_t device_none[1] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.devices     = device_none;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (model == nullptr) {
        std::fprintf(stderr, "bias_factor_stat: %s: cannot load the model\n", gguf_path.c_str());
        return 2;
    }

    // 7. the text's tokens, as the perplexity tool tokenizes: add_special, no parse_special.
    std::vector<llama_token> toks(text.size() + 16, 0);
    int n_tok = llama_tokenize(llama_model_get_vocab(model), text.data(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), true, false);
    if (n_tok < 0) {
        toks.assign((size_t) -n_tok, 0);
        n_tok = llama_tokenize(llama_model_get_vocab(model), text.data(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), true, false);
    }
    if (n_tok < bfs_rows) {
        std::fprintf(stderr, "bias_factor_stat: %d tokens in the text, %d needed\n", n_tok, bfs_rows);
        llama_model_free(model);
        return 2;
    }

    // 8. the context: one batch of 1,024 tokens, no offload, the callback.
    bfs_eval_state st;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = bfs_n_ctx;
    cp.n_batch         = bfs_rows;
    cp.n_ubatch        = bfs_rows;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.op_offload      = false;
    cp.offload_kqv     = false;
    cp.cb_eval         = bfs_eval_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        std::fprintf(stderr, "bias_factor_stat: %s: cannot create the context\n", gguf_path.c_str());
        llama_model_free(model);
        return 2;
    }

    llama_batch batch = llama_batch_get_one(toks.data(), bfs_rows);
    const int drc = llama_decode(ctx, batch);
    if (drc != 0) {
        std::fprintf(stderr, "bias_factor_stat: llama_decode returned %d\n", drc);
        llama_free(ctx);
        llama_model_free(model);
        return 2;
    }

    // 9. the callback's findings, then the take count per slot.
    if (!st.error.empty()) {
        std::fprintf(stderr, "bias_factor_stat: %s\n", st.error.c_str());
        llama_free(ctx);
        llama_model_free(model);
        return 2;
    }
    int bad_takes = 0;
    for (int il = 0; il < hp.n_slot; ++il) {
        const int k = st.takes.count(il) != 0 ? st.takes[il] : 0;
        if (k != 1) {
            std::fprintf(stderr, "bias_factor_stat: Rcur taken %d times on layer %d\n", k, il);
            bad_takes = 1;
        }
    }
    if (bad_takes != 0) {
        llama_free(ctx);
        llama_model_free(model);
        return 5;
    }
    if (st.n_head < 1) {   // covered by the take check; kept for the shape of the record
        llama_free(ctx);
        llama_model_free(model);
        return 5;
    }

    // 10. the record lines, then a statistic per slot and the verdict.
    int n_swa = 0;
    for (int il = 0; il < hp.n_slot; ++il) {
        if (!slot_glb[il]) {
            ++n_swa;
        }
    }
    std::printf("[bfs] model: %s %lld bytes | arch %s | layers %d (swa %d, glb %d) | n_head %d | "
                "extent %d window %d clip %g alpha %g floor %g\n",
                bfs_basename(gguf_path).c_str(), model_size, hp.arch.c_str(),
                hp.n_slot, n_swa, hp.n_slot - n_swa, st.n_head,
                hp.extent, hp.window, hp.clip, hp.alpha, hp.floor_len);
    std::printf("[bfs] text: %s %lld bytes | %d tokens | rows %d = tokens [0, %d), positions 0..%d\n",
                bfs_basename(text_path).c_str(), text_size, n_tok, bfs_rows, bfs_rows, bfs_rows - 1);
    print_columns();

    std::vector<bfs_layer> layers;
    layers.reserve((size_t) hp.n_slot);
    for (int il = 0; il < hp.n_slot; ++il) {
        const int p = slot_p[il];
        const int e = bias_extent[p];
        const std::vector<float> & B = bias[p];
        const std::vector<float> & R = st.rcur[il];
        const bfs_layer L = bfs_layer_stat(il, p, R.data(), B.data(), st.n_head, e,
                                           bfs_rows, slot_glb[il], hp.alpha, hp.floor_len, threads);
        print_layer_line(L);
        layers.push_back(L);
    }

    // the thresholds and the checks of the run
    std::printf("[bfs] thresholds: rms <= 1.0e-03, p999 <= 4.0e-03, max <= 1.6e-02\n");
    double ctl = 0.0;
    for (const auto & L : layers) {
        ctl = std::max(ctl, L.max[bfs_cand_f64]);
    }
    std::printf("[bfs] control f64: max %.3e over %d layers: %s\n",
                ctl, (int) layers.size(), ctl == 0.0 ? "OK" : "BROKEN");

    int k_drop = 0, k_bf = 0;
    for (const auto & L : layers) {
        if (bfs_over(L, bfs_cand_drop15)) ++k_drop;
        if (bfs_over(L, bfs_cand_bf16))   ++k_bf;
    }
    std::printf("[bfs] mutant drop15: %s (%d of %d layers over a threshold)\n",
                k_drop > 0 ? "FAIL as it must" : "PASS: the mutant is not seen",
                k_drop, (int) layers.size());
    std::printf("[bfs] mutant bf16: %s (%d of %d layers over a threshold)\n",
                k_bf > 0 ? "FAIL" : "PASS", k_bf, (int) layers.size());

    const bfs_verdict_result v = bfs_verdict(layers);
    std::printf("%s\n", v.line.c_str());
    std::fflush(stdout);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (ctl != 0.0) {
        return 5;   // the control did not reproduce the exact value: the tool distrusts itself
    }
    return v.code;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) {
        return run_selftest();
    }

    std::string gguf_path, text_path;
    int threads = bfs_default_thr;
    bool bad = false;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (std::strcmp(a, "-m") == 0 && i + 1 < argc) {
            gguf_path = argv[++i];
        } else if (std::strcmp(a, "-f") == 0 && i + 1 < argc) {
            text_path = argv[++i];
        } else if (std::strcmp(a, "-t") == 0 && i + 1 < argc) {
            const char * s = argv[++i];
            char * end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == nullptr || *end != '\0' || v < 1) {
                bad = true;
            } else {
                threads = (int) v;
            }
        } else {
            bad = true;
        }
    }
    if (bad || gguf_path.empty() || text_path.empty()) {
        std::fprintf(stderr,
                "usage: bias_factor_stat --selftest | bias_factor_stat -m <gguf> -f <text> [-t <threads>]\n");
        return 2;
    }
    return run_model(gguf_path, text_path, threads);
}
