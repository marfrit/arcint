// Device-free tests for the DPAS flash-attention prompt kernels' head-size answer
// (ggml-opencl-fa-dpas-route.h).
//
// GPT-OSS 20B attends with head 64 over an f16 K/V cache. Its prompts on Intel Xe
// log op=FLASH_ATTN head=64 kv=f16 n_q=9+ path=f32_f16 reason=no-dpas-kernel: the DPAS
// kernel is built once a head size (-DDK=256, -DDK=128) and the dispatcher maps only
// those two, so the call falls to flash_attn_f32_f16.cl, which runs the Q K^T product on
// the ordinary ALUs. The kernel's own arithmetic is head-size free (KC, NKB, NDC, the
// local tile and every loop count derive from DK), so a -DDK=64 build of the plain prompt
// form plus the dispatch entry is the whole change.
//
// T-N asks the rule the head sizes: 256 and 128 as today under any K/V type, 64 with an
// f16 cache, not 64 with a quantized one (those forms are not built there), and -1 for an
// asymmetric pair, for 512 (the sinks carve-out is its own route) and for a size no build
// names. It pins the entry's -DDK=, which entries the startup builds, which carry the
// whole build family and the kernel arrays' size.
// T-A reads the backend: the arrays are sized by the rule, the build loop's bound, its
// -DDK= and its skip come from it, the FA_CARRY, quantized and GQA decode arms stay on the
// entries that have those builds, the prompt branch asks the rule (and its opt-out switch
// enters the rule as the cache type, so it cannot move 256 and 128), and the two head-size
// maps that must not follow keep their own (the GQA-wide arm and the indexed bias, whose
// variants exist at 256/128 only).
// T-K reads the kernel: the head size is a build option, and the compile-time guards hold
// at 64 with the build's own FA_SG / NSG / BK. The offline compile is its own case
// (test-opencl-fa-dpas-ocloc.sh, ocloc, no GPU).
// T-P puts the two sides side by side: the kernel's parameter list, from its .cl signature,
// against the argument list every prompt launch sets in the backend, argument by argument
// (kind and size). The head-64 entry is the first call that reaches the in-place form
// without the second form beside it, and that form set 35 of the 43 parameters and stopped
// at v_ne3: clEnqueueNDRangeKernel then answered -52, CL_INVALID_KERNEL_ARGS. The class is
// a user-space one, so the two texts are its proof.
//
// -DFA_DPAS_ROUTE_RED compiles the rule as it was before the head-64 entry: T-N fails on
// it, the audits stay green because they read the shipped sources.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-fa-dpas-route.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

static std::string read_file(const char * path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool has(const std::string & s, const char * needle) {
    return s.find(needle) != std::string::npos;
}

//------------------------------------------------------------------------------
// T-N: the rule
//------------------------------------------------------------------------------

static void t_rule(void) {
    // the two entries as they were, for any K/V cache type
    CHECK(ggml_cl_fa_dpas_idx(256, 256, 1) == 0, "head 256 f16 KV is entry 0, is %d", ggml_cl_fa_dpas_idx(256, 256, 1));
    CHECK(ggml_cl_fa_dpas_idx(256, 256, 0) == 0, "head 256 quantized KV is entry 0");
    CHECK(ggml_cl_fa_dpas_idx(128, 128, 1) == 1, "head 128 f16 KV is entry 1");
    CHECK(ggml_cl_fa_dpas_idx(128, 128, 0) == 1, "head 128 quantized KV is entry 1");

    // GPT-OSS 20B: head 64 over an f16 cache
    CHECK(ggml_cl_fa_dpas_idx(64, 64, 1) == GGML_CL_FA_DPAS_IDX_64,
          "head 64 f16 KV takes the DPAS prompt entry %d, is %d", GGML_CL_FA_DPAS_IDX_64, ggml_cl_fa_dpas_idx(64, 64, 1));
    // its q8_0 / q4_0 forms are not built at 64, so a quantized cache keeps the fallback
    CHECK(ggml_cl_fa_dpas_idx(64, 64, 0) == -1, "head 64 with a quantized cache stays unentry'd, is %d",
          ggml_cl_fa_dpas_idx(64, 64, 0));

    // the sizes no prompt kernel covers
    CHECK(ggml_cl_fa_dpas_idx(512, 512, 1) == -1, "head 512 is not a request's entry (the sinks carve-out is)");
    CHECK(ggml_cl_fa_dpas_idx(96, 96, 1) == -1, "head 96 has no build");
    CHECK(ggml_cl_fa_dpas_idx(32, 32, 1) == -1, "head 32 has no build");
    CHECK(ggml_cl_fa_dpas_idx(0, 0, 1) == -1, "head 0 has no build");
    CHECK(ggml_cl_fa_dpas_idx(-8, -8, 1) == -1, "a negative head size has no build");
    // an asymmetric head: no kernel takes it (the same rule as before)
    CHECK(ggml_cl_fa_dpas_idx(256, 128, 1) == -1, "d_head_v below d_head_q has no build");
    CHECK(ggml_cl_fa_dpas_idx(128, 256, 1) == -1, "d_head_v above d_head_q has no build");
    CHECK(ggml_cl_fa_dpas_idx(64, 128, 1) == -1, "head 64 with 128 columns has no build");
    CHECK(ggml_cl_fa_dpas_idx(128, 64, 1) == -1, "head 128 with 64 columns has no build");

    // the -DDK= the build loop compiles each entry with
    CHECK(ggml_cl_fa_dpas_dk(0) == 256, "entry 0 is DK 256");
    CHECK(ggml_cl_fa_dpas_dk(1) == 128, "entry 1 is DK 128");
    CHECK(ggml_cl_fa_dpas_dk(GGML_CL_FA_DPAS_IDX_512) == 512, "entry 2 is DK 512");
    CHECK(ggml_cl_fa_dpas_dk(GGML_CL_FA_DPAS_IDX_64) == 64, "the new entry is DK 64");
    CHECK(ggml_cl_fa_dpas_dk(-1) == -1 && ggml_cl_fa_dpas_dk(GGML_CL_FA_DPAS_NIDX) == -1,
          "an entry outside the arrays has no head size");

    // the startup builds every entry but the 512 one, which comes on first use
    CHECK(ggml_cl_fa_dpas_startup(0) && ggml_cl_fa_dpas_startup(1), "256 and 128 build at startup");
    CHECK(!ggml_cl_fa_dpas_startup(GGML_CL_FA_DPAS_IDX_512), "512 does not build at startup");
    CHECK(ggml_cl_fa_dpas_startup(GGML_CL_FA_DPAS_IDX_64), "head 64 builds at startup");
    CHECK(!ggml_cl_fa_dpas_startup(-1) && !ggml_cl_fa_dpas_startup(GGML_CL_FA_DPAS_NIDX),
          "outside the arrays nothing builds");

    // the FA_CARRY, quantized K/V and GQA decode builds stay on 256 and 128
    CHECK(ggml_cl_fa_dpas_full(0) && ggml_cl_fa_dpas_full(1), "entries 0 and 1 keep the whole build family");
    CHECK(!ggml_cl_fa_dpas_full(GGML_CL_FA_DPAS_IDX_512), "the 512 entry builds its family on first use");
    CHECK(!ggml_cl_fa_dpas_full(GGML_CL_FA_DPAS_IDX_64), "head 64 builds the plain prompt only");
    CHECK(!ggml_cl_fa_dpas_full(-1), "no entry is not a full one");

    // the arrays' size covers every entry the rule can answer
    CHECK(GGML_CL_FA_DPAS_NIDX > GGML_CL_FA_DPAS_IDX_64, "the arrays hold the head-64 entry");
    CHECK(GGML_CL_FA_DPAS_NIDX == 4, "the entries are 256, 128, 512 and 64, NIDX is %d", GGML_CL_FA_DPAS_NIDX);
    for (int dk : { 256, 128, 64, 512, 96 }) {
        const int i = ggml_cl_fa_dpas_idx(dk, dk, 1);
        CHECK(i < GGML_CL_FA_DPAS_NIDX, "the answer for head %d (%d) is an entry of the arrays", dk, i);
    }
}

//------------------------------------------------------------------------------
// T-A: the backend reads the rule
//------------------------------------------------------------------------------

#ifdef FA_DPAS_ROUTE_OPENCL_SRC_PATH
static void t_audit(const std::string & src) {
    CHECK(!src.empty(), "the backend source is readable");
    if (src.empty()) {
        return;
    }
    CHECK(has(src, "#include \"ggml-opencl-fa-dpas-route.h\""), "the backend includes the route header");

    // every array a prompt index can reach is sized by the rule
    for (const char * a : { "cl_kernel kernel_fa_dpas_dk[GGML_CL_FA_DPAS_NIDX]",
                            "cl_kernel kernel_fa_dpas_q_dk[GGML_CL_FA_DPAS_NIDX][3]",
                            "cl_kernel kernel_fa_dpas_carry_dk[GGML_CL_FA_DPAS_NIDX]",
                            "cl_kernel kernel_fa_q_blk_dk[GGML_CL_FA_DPAS_NIDX]",
                            "cl_kernel kernel_fa_dpas2_dk[GGML_CL_FA_DPAS_NIDX]",
                            "kernel_fa_dpas2_carry_dk[GGML_CL_FA_DPAS_NIDX]",
                            "kernel_fa_q_to_f16_dk[GGML_CL_FA_DPAS_NIDX]",
                            "cl_kernel kernel_fa_dpas2_comb_dk[GGML_CL_FA_DPAS_NIDX]" }) {
        CHECK(has(src, a), "the array %s is sized by the rule", a);
    }

    // the startup loop: its bound, its skip and its head size all come from the rule
    CHECK(has(src, "for (int di = 0; di < GGML_CL_FA_DPAS_NIDX; ++di) {"), "the build loop runs to the rule's size");
    CHECK(has(src, "if (!ggml_cl_fa_dpas_startup(di)"), "the build loop skips the entry that comes on first use");
    CHECK(has(src, "const int dk = ggml_cl_fa_dpas_dk(di);"), "the build loop takes -DDK= from the rule");
    // the head-64 form is the sub-group 16 build: sub-group 8 shares its tile budget with
    // the 256-wide kernel and its build is not what GPT-OSS needs
    CHECK(has(src, "di == GGML_CL_FA_DPAS_IDX_64 && sg != 16"), "head 64 builds on sub-group 16 only");
    // the forms that exist at 256/128 only keep asking the rule
    CHECK(has(src, "sg == 16 && ggml_cl_fa_dpas_full(di)"), "the FA_CARRY build stays on the full entries");
    CHECK(has(src, "kernel_fa_dpas_dk[di] != nullptr && ggml_cl_fa_dpas_full(di) &&"), "the quantized builds stay on the full entries");
    CHECK(has(src, "&& ggml_cl_fa_dpas_full(fa_dki) &&"), "the GQA decode arm stays on the entries that build it");
    // a head size whose kernel did not build says so, as 256 and 128 do
    CHECK(has(src, "\"not-built\", \"fa_dpas_64\""), "a missing head-64 build is reported by name");

    // the prompt branch asks the rule, with the cache type it cannot know otherwise
    CHECK(has(src, "ggml_cl_fa_dpas_idx((int) d_head_q, (int) d_head_v, is_mixed && fa64_on ? 1 : 0)"),
          "the dispatcher maps the head size through the rule");
    // the head-64 form has an opt-out, and it reaches the rule as its f16-cache input: the
    // 256 and 128 entries do not read that input, so the switch cannot move them
    CHECK(has(src, "getenv(\"GGML_OPENCL_FA_DPAS_64\")"), "the head-64 entry has a switch");
    CHECK(has(src, "is_mixed && fa64_on ? 1 : 0"), "the switch enters the rule as the cache type");
    CHECK(has(src, "? \"switched-off\" : \"no-dpas-kernel\""), "a switched-off call is not reported as a missing kernel");
    CHECK(has(src, "const int fa_pi  = intel512 ? 2 : fa_dki;"), "the sinks carve-out still picks the 512 entry");

    // the two maps that must NOT follow: their variants are not built at 64
    CHECK(has(src, "dki_w = d_head_q == 256 && d_head_v == 256 ? 0 : d_head_q == 128 && d_head_v == 128 ? 1 : -1;"),
          "the GQA-wide arm keeps its own 256/128 map");
    CHECK(has(src, "fa_dki = dk == 256 && dv == 256 ? 0 : dk == 128 && dv == 128 ? 1 : -1;"),
          "the indexed-bias prompt map keeps its own 256/128 form");
    // flash_attn_dpas2.cl stays at 256/128: head 64 runs v1, so the arrays' other entries
    // are never asked for a kernel the second form does not have
    CHECK(has(src, "for (int di = 0; di < 2 && ok; ++di) {"), "the second form still builds its own two head sizes");
}
#endif

//------------------------------------------------------------------------------
// T-P: the kernel's parameter list against the launch's argument list
//------------------------------------------------------------------------------

#ifdef FA_DPAS_ROUTE_OPENCL_SRC_PATH
#ifdef FA_DPAS_ROUTE_CL_PATH

// the source without its line comments: the signature is read with the ')' of a
// parameter's own comment taken out of the way
static std::string without_comments(const std::string & s) {
    std::string out;
    std::istringstream is(s);
    std::string line;
    while (std::getline(is, line)) {
        const size_t comment = line.find("//");
        out += (comment == std::string::npos ? line : line.substr(0, comment)) + "\n";
    }
    return out;
}

// one code letter a parameter's kind: 'p' a buffer, 'u' an unsigned long, 'i' an int,
// 'f' a float. The bound argument carries the same kind in its sizeof().
static char kind_of(const std::string & param) {
    if (param.find('*') != std::string::npos || param.find("cl_mem") != std::string::npos ||
        param.find("void") != std::string::npos) return 'p';
    if (param.find("ulong") != std::string::npos) return 'u';
    if (param.find("float") != std::string::npos) return 'f';
    return 'i';
}

// the kinds of a comma-separated parameter list
static std::vector<char> kinds(const std::string & params) {
    std::vector<char> out;
    std::istringstream is(params);
    std::string piece;
    while (std::getline(is, piece, ',')) {
        if (piece.find_first_not_of(" \t\n\r") == std::string::npos) {
            continue;
        }
        out.push_back(kind_of(piece));
    }
    return out;
}

// the parameter list of the prompt kernel in a .cl source, the plain form in base and the
// FA_CARRY block in carry (that block is what a carried launch binds beside the base list)
static bool signature(const std::string & cl_raw, std::string & base, std::string & carry) {
    const std::string cl = without_comments(cl_raw);
    const size_t at = cl.find("kernel void flash_attn_f32_f16_dpas(");
    if (at == std::string::npos) {
        return false;
    }
    const size_t open = cl.find('(', at), close = cl.find(')', open);
    if (close == std::string::npos) {
        return false;
    }
    std::istringstream is(cl.substr(open + 1, close - open - 1));
    std::string line;
    bool in_carry = false;
    while (std::getline(is, line)) {
        const size_t comment = line.find("//");
        if (comment != std::string::npos) {
            line = line.substr(0, comment);
        }
        if (line.find("#ifdef FA_CARRY") != std::string::npos) { in_carry = true;  continue; }
        if (line.find("#endif") != std::string::npos)         { in_carry = false; continue; }
        (in_carry ? carry : base) += line + "\n";
    }
    return true;
}

// the arguments every prompt launch sets, in order and in as many lists as there are
// launches: a list runs until the next enqueue, and the key block the arguments looped over
// (nbs[N]) stands for N of them
static std::vector<std::vector<char>> launches(const std::string & src) {
    std::vector<std::vector<char>> out;
    std::vector<char> run;
    const std::string key = "clSetKernelArg(kd,";
    size_t pos = 0, last = 0;
    while ((pos = src.find(key, pos)) != std::string::npos) {
        const size_t sz = src.find("sizeof(", pos), end = sz == std::string::npos ? std::string::npos : src.find(')', sz);
        if (end == std::string::npos) {
            return out;
        }
        const std::string between = src.substr(last, pos - last);
        if (between.find("enqueue_ndrange_kernel") != std::string::npos) {
            if (!run.empty()) {
                out.push_back(run);
                run.clear();
            }
        }
        size_t repeat = 1;
        const size_t arr = between.find("nbs[");
        if (arr != std::string::npos) {
            const size_t close = between.find(']', arr);
            if (close != std::string::npos) {
                repeat = (size_t) atoi(between.substr(arr + 4, close - arr - 4).c_str());
            }
        }
        for (size_t i = 0; i < repeat; ++i) {
            run.push_back(kind_of(src.substr(sz + 7, end - sz - 7)));
        }
        last = pos = end;
    }
    if (!run.empty()) {
        out.push_back(run);
    }
    return out;
}

static void t_args(const std::string & src, const std::string & cl_raw) {
    const std::string cl = without_comments(cl_raw);
    std::string base, carry;
    CHECK(signature(cl, base, carry), "the kernel's parameter list is readable");
    const std::vector<char> kp = kinds(base), kc = kinds(carry);
    // 35 through v_ne3, then the 0144 pair: the sink and its offset, the indexed bias's
    // table, its bin count and its bins
    CHECK(kp.size() == 43, "the kernel takes 43 parameters in its plain form, reads %zu", kp.size());
    CHECK(kc.size() == 4, "the FA_CARRY block adds 4 parameters, reads %zu", kc.size());
    if (kp.size() != 43) {
        return;
    }
    // both builds of the file (sub-group 16 and 8) take the same list; only the
    // sub-group 16 one adds the FA_CARRY block
    const size_t second = cl.find("kernel void flash_attn_f32_f16_dpas(", cl.find("kernel void flash_attn_f32_f16_dpas(") + 1);
    std::string base2, carry2;
    if (second != std::string::npos) {
        const size_t open = cl.find('(', second), close = cl.find(')', open);
        std::string sig = cl.substr(open + 1, close - open - 1), unused;
        std::istringstream is(sig);
        std::string line;
        bool in_carry = false;
        while (std::getline(is, line)) {
            const size_t comment = line.find("//");
            if (comment != std::string::npos) line = line.substr(0, comment);
            if (line.find("#ifdef FA_CARRY") != std::string::npos) { in_carry = true;  continue; }
            if (line.find("#endif") != std::string::npos)         { in_carry = false; continue; }
            (in_carry ? carry2 : base2) += line + "\n";
        }
        CHECK(kinds(base2) == kp, "the sub-group 8 build takes the same parameter list");
    }

    const std::vector<std::vector<char>> runs = launches(src);
    CHECK(runs.size() == 1, "the prompt forms bind one argument list, the backend has %zu", runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        const std::vector<char> & a = runs[i];
        const size_t head = 35, tail = kp.size() - head;
        // the arguments up to v_ne3 are unconditional in every form (f16 in place, the
        // quantized kernels, FA_CARRY, the 512 one); the sink and bias pair closes the
        // list after the optional middle blocks
        bool head_ok = a.size() >= head;
        for (size_t j = 0; head_ok && j < head; ++j) {
            head_ok = a[j] == kp[j];
            CHECK(a[j] == kp[j], "launch %zu, argument %zu: the kernel takes '%c', the launch binds '%c'", i, j, kp[j], a[j]);
        }
        CHECK(head_ok, "launch %zu sets the %zu arguments up to v_ne3", i, head);
        CHECK(a.size() >= kp.size(),
              "launch %zu sets %zu of the kernel's %zu arguments: the %zu after v_ne3 (the sink and its offset,\n"
              "  the indexed bias's table, its bin count, its bins and strides) are never bound, so\n"
              "  clEnqueueNDRangeKernel answers -52 CL_INVALID_KERNEL_ARGS",
              i, a.size(), kp.size(), tail);
        if (a.size() < kp.size()) {
            continue;
        }
        for (size_t j = 0; j < tail; ++j) {
            const char got = a[a.size() - tail + j];
            CHECK(got == kp[head + j], "launch %zu, tail argument %zu (kernel parameter %zu): the kernel takes '%c', the launch binds '%c'",
                  i, j, head + j, kp[head + j], got);
        }
    }
    // the in-place form is one of them, not a list of its own
    CHECK(has(src, "run_fa(kd, false, k_data_device"), "the in-place prompt form goes through the shared argument list");
}

#endif
#endif

//------------------------------------------------------------------------------
// T-K: the kernel's own arithmetic at head 64
//------------------------------------------------------------------------------

#ifdef FA_DPAS_ROUTE_CL_PATH
static void t_kernel(const std::string & cl) {
    CHECK(!cl.empty(), "the kernel source %s is readable", FA_DPAS_ROUTE_CL_PATH);
    if (cl.empty()) {
        return;
    }
    // the head size is a build option, and everything else derives from it
    CHECK(has(cl, "#ifndef DK") && has(cl, "#define DK 256"), "the kernel takes its head size from -DDK=");
    CHECK(has(cl, "#define DV DK"), "V's columns follow DK");
    CHECK(has(cl, "#define KC (DK / 16)"), "the a-operand chain count derives from DK");
    CHECK(has(cl, "#define NKB (BK / 16)"), "the key block count derives from BK");
    CHECK(has(cl, "local half kv[BK * DK];"), "the local tile is BK x DK");

    // the guards of the sub-group 16 form, with the build's own options (FA_SG 16,
    // NSG 16, BK 32) at every head size the rule names
    CHECK(has(cl, "#if BK * DK / 8 > 4 * NTHR"), "the tile guard is compiled");
    CHECK(has(cl, "#if KC % 2 != 0"), "the two-chain guard is compiled");
    CHECK(has(cl, "#if DVH != DV"), "the one-work-group-a-head guard is compiled");
    for (int dk : { 256, 128, 64 }) {
        const int nsg = 16, sg = 16, bk = 32, nthr = nsg * sg;
        const int kc = dk / 16, nkb = bk / 16, ndc = dk / 16;
        CHECK(dk % 16 == 0, "head %d is a whole number of 16-wide DPAS steps", dk);
        CHECK(bk * dk / 8 <= 4 * nthr, "head %d: a K/V tile is %d units a work-item, the guard allows %d",
              dk, bk * dk / 8, 4 * nthr);
        CHECK(kc % 2 == 0, "head %d: Q K^T runs as two chains over %d halves of DK / 16", dk, kc);
        CHECK(nkb == 2 && ndc == kc, "head %d: NKB %d, NDC %d", dk, nkb, ndc);
        CHECK(bk * dk * 2 <= 16384, "head %d: the local tile is %d bytes, within the 256-wide kernel's",
              dk, bk * dk * 2);
    }
}
#endif

//------------------------------------------------------------------------------
// T-S: the offline compile case names every entry the startup builds
//------------------------------------------------------------------------------

#ifdef FA_DPAS_ROUTE_OCLOC_SH_PATH
static void t_ocloc_list(const std::string & sh) {
    CHECK(!sh.empty(), "the offline compile case is readable");
    if (sh.empty()) {
        return;
    }
    for (int di = 0; di < GGML_CL_FA_DPAS_NIDX; ++di) {
        if (!ggml_cl_fa_dpas_startup(di)) {
            continue;
        }
        const std::string want = std::string("-DDK=") + std::to_string(ggml_cl_fa_dpas_dk(di));
        CHECK(has(sh, want.c_str()), "the offline compile case builds the entry's head size (%s)", want.c_str());
    }
}
#endif

int main(void) {
    t_rule();
#ifdef FA_DPAS_ROUTE_OPENCL_SRC_PATH
    t_audit(read_file(FA_DPAS_ROUTE_OPENCL_SRC_PATH));
#endif
#ifdef FA_DPAS_ROUTE_CL_PATH
    t_kernel(read_file(FA_DPAS_ROUTE_CL_PATH));
#endif
#if defined(FA_DPAS_ROUTE_OPENCL_SRC_PATH) && defined(FA_DPAS_ROUTE_CL_PATH)
    t_args(read_file(FA_DPAS_ROUTE_OPENCL_SRC_PATH), read_file(FA_DPAS_ROUTE_CL_PATH));
#endif
#ifdef FA_DPAS_ROUTE_OCLOC_SH_PATH
    t_ocloc_list(read_file(FA_DPAS_ROUTE_OCLOC_SH_PATH));
#endif

    if (g_bad == 0) {
        std::printf("OK: %d checks\n", g_ok);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_bad, g_ok + g_bad);
    return 1;
}
