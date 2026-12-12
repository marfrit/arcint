// 0260: device-free tests for the {SSM_CONV, [RESHAPE], ADD} fusion's shape rule, its match rule and its
// switch (T-R, T-G, the switch), and for the dispatch's call sites (T-S). No GPU, no OpenCL runtime: the
// CPU never runs the OpenCL dispatch, so T-R and T-G test the rule a dispatch would call and T-S reads the
// dispatch's text. That the rule is reached and the launch fused is the card case (0261, the
// SSM_CONV_ADD_TWIN in test-backend-ops, with its TAKEN line); nothing here proves a launch.
//
// The rule's form, its refusals and their names are the brief's: {SSM_CONV, [RESHAPE], ADD} only, the
// SCALE left its own node and its own rounding. GGML_OPENCL_FUSE_CONV_ADD reads patch 0274's one text rule
// (the helper's fifth slot, GGML_INKLING_SWITCH_FUSE_CONV_ADD): unset is NULL and wanted 2 (the default since
// 0288, item C plus the tail); the words 1, on, true and yes are "1" and wanted 1 (item C exactly as
// card-proven); 0, off, false and no are "0" and wanted 0; the mode word tail in any case is "tail" and wanted
// 2; any other text is NULL and unknown (0274's one WARN) and wanted 2, as unset. The off words leave every
// route as at the base, with no line. The rule is reached from a branch placed
// before the stock adjacency refusal in ggml_opencl_can_fuse; its refuse reasons are `type`, `n-seqs`,
// `residual-shape`, `layout`, `uses`, `not-adjacent`, and the dispatch-only `alias` and `not-built`.
//
// T-R: the shape rule on export lines. The data is the prefill graph of Inkling 2 Mini in
// contrib/refkernels/trellis-fa/fixtures/, verbatim: lines 1-10 (ADD, op field 2) and 224-227 (SSM_CONV,
// the older tree's op field 77; this tree's enum is 78) of each of the six files, 84 lines, in the
// { file, line, text } table below. The format is the export tool's: op type ne[4] n_params params n_src
// { type ne[4] nb[4] } name. Those exports were written with the Inkling switches off (no DEPTH_MIX line,
// the FA lines' port flag 0) by a tree older than GGML_OP_DEPTH_MIX. The production units run
// GGML_OPENCL_DEPTH_MIX=1, GGML_OPENCL_LOOP_CONTROL=f32, GGML_OPENCL_FA_PORT=1,
// GGML_OPENCL_FA_PORT_SPLIT=1, GGML_OPENCL_Q8_2D=2, KV q8_0:q4_0, ubatch 1024; no export at that full flag
// set and ub 1024 exists, it is owed by the coordinator. The conv tail's nodes and shapes do not depend on
// those switches: convolve reads none of them, and its four call sites pass a MUL_MAT's or the MoE's
// output either way. The knob-on exports of another branch hold the same four SSM_CONV shapes, taps 4,
// one stream.
//
// An export line carries no edges: which ADD follows which conv is the coordinator's pairing by shape,
// and every check below names that pairing in its label. An ADD's and a conv's result is a fresh
// contiguous tensor, so its nb is computed from its ne (nb0 = 4, nb[i] = nb[i-1] * ne[i-1]); the export
// does not carry the result's nb. Every check calls ggml_cl_conv_add_shape_refuse and never computes
// contiguity or shape equality itself. The mutation the implementer runs: dropping
// `!ggml_is_contiguous(residual)` from the layout step fails exactly the two `layout` rows per file, 12
// FAIL lines.
//
// T-G: the match rule on product-built graphs. No export shows node order, the RESHAPE or more than one
// stream, so these graphs are derived from src/models/inkling2.cpp:303-335 and not from an export; the
// export at the units' flags is owed by the coordinator. The calls are the product's: cur [C, T*S], the
// past view [n_conv-1, C, S], w [n_conv, C], the concat of past and the transposed 3-D reshape of cur,
// the ssm_conv, its 2-D reshape, the add of cur and the reshape, and the scale 1/sqrt(n_conv + 1) behind
// it. The mutation the implementer runs: dropping the n-seqs step fails exactly the six S = 2 graphs,
// 6 FAIL lines, their reason becoming `residual-shape`.
//
// The clause variants (round 2): one product-built graph a clause, each with the one mutation of the
// rule that reds exactly it:
//   `type`         a residual off F32; dropping the type clause of the shape rule -> 1 FAIL line;
//   `add-layout`   an ADD in place onto a strided residual view, so the ADD's own output inherits the
//                  stride. An ADD's output is a duplicate or a view of its first source, and the first
//                  source is the strided residual or the (contiguous) conv/RESHAPE, so a non-contiguous
//                  ADD cannot be built with a contiguous residual and no single-term mutation isolates
//                  the `add` term: dropping both the `add` and the `residual` contiguity terms reds it
//                  together with T-R's 12 layout rows (13 FAIL lines), while dropping the `residual`
//                  term alone leaves it refused by the `add` term;
//   `conv`         no variant: the SSM_CONV node is a fresh contiguous tensor made by ggml_ssm_conv and
//                  no product constructor gives it another stride, so clause 4's `conv` term cannot be
//                  reddened through a product-built graph; reported, not decided here;
//   `compute`      the product graph with the conv's COMPUTE flag cleared -> NONE; dropping the COMPUTE
//                  test of step 1 -> 1 FAIL line;
//   `output`       ggml_set_output on the reshape (it marks the conv too, the reshape's view source)
//                  -> REFUSE `uses`; dropping the OUTPUT term of step 5 -> 1 FAIL line;
//   `uses-reshape` a second use of the RESHAPE -> REFUSE `uses`; dropping the RESHAPE use-count term of
//                  step 5 -> 1 FAIL line;
//   `view`         a VIEW where the product has its RESHAPE -> NONE; accepting a VIEW in place of the
//                  RESHAPE in step 2 -> 1 FAIL line;
//   `last-conv`    the conv as the graph's last node -> NONE; treating step 3's past-the-graph case as
//                  REFUSE `not-adjacent` -> 1 FAIL line.
//
// T-S: the dispatch's text only, read from GGML_OPENCL_SRC_PATH: that the header is included, that the
// can_fuse branch calls the match and the alias check and carries the DOWNGRADE format string, that the
// pass names the two-op pattern with the switch, and that the switch's reader calls the switch rule.
// A source check proves the dispatch names the rule; it does not prove the launch. The mutation the
// implementer runs: deleting the conv-add branch from ggml_opencl_can_fuse fails T-S's second and third
// check, 2 FAIL lines.
//
// 0442 (T-L, T-M): the rule reads through the nodes between the RESHAPE and the ADD that reads it, when every
// one is liftable (a view, CONT or MUL) and at most GGML_CL_CONV_ADD_LIFT_MAX of them; the dispatch runs them
// ahead of the conv. This is Inkling 2's dynamic-tap site (src/models/inkling2.cpp convolve(), the K and V
// sites of the full-attention layers): the first tap's term is built between the conv's RESHAPE and the ADD
// of the conv and that term, eight nodes, which the rule before 0442 refused with `not-adjacent` (16 a verify
// step on the card). T-L builds the site as convolve() does, the past a view of the recurrent history at the
// site's channel offset, at Inkling 2 Mini's K/V geometry (1024 channels, 8 heads, 4 taps; the export lines
// above show those SSM_CONV and MUL shapes), and checks the plan: FUSE, the ADD of the conv and the first
// term, the term the residual, the eight lifted nodes. Controls that stay refused for their own reason: the
// CONT of 0261's twin (it reads the RESHAPE: `not-adjacent`), a non-liftable op in between (`not-adjacent`),
// one lifted node past the bound (`not-adjacent`), a lifted node reading the conv (`uses`), two streams
// (`n-seqs`). T-M replays the lifted order on the CPU backend: the site computed in its graph order and in the
// dispatch's order (the lifted nodes moved ahead of the conv, every computed tensor poisoned in between) give
// the same bytes; a control order that moves the ADD ahead of the conv must not (the check can fail). The
// mutation: GGML_CL_CONV_ADD_RED=30 (the rule before 0442) fails the T-L FUSE rows and the dyn row of T-G.
//
// T-A: the same site with the memory the real graph allocator gives it (ggml_gallocr, which hands a dead tensor's
// memory to a later one), the history and the weight in a buffer of their own as in the model. T-M's tensors never
// share memory, so it cannot see a lifted node that writes where the conv still reads. On Inkling's chain no lifted
// launch may reach the conv's two sources or, but for the node it is or in place, the residual, the ADD's result lies
// over nothing still read, and the lifted order gives the graph order's bytes at those addresses. Two graphs the rule must refuse: a chain whose
// conv and first window are x's only readers, where the allocator gives the MUL x's own memory (`alias`; the lifted
// order's bytes really differ there), and a chain whose lifted MUL the MoE combine takes (`lift`). The mutation:
// GGML_CL_CONV_ADD_RED=31 (the lift rule accepts everything) fails both.
#include "ggml-opencl-conv-add.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

static int g_bad = 0;

#define CHECK(cond, what) do { if (!(cond)) { std::printf("FAIL: conv-add %s\n", what); ++g_bad; } } while (0)

// the fixture lines, verbatim: { file, line, text }
struct fixture_line {
    const char * file;
    int line;
    const char * text;
};
static const fixture_line k_fixture_lines[] = {
    { "inkling-ub512.txt", 1, "2 0 128 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub512.txt", 2, "2 0 128 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 512 1 1 4 512 262144 262144 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub512.txt", 3, "2 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-ub512.txt", 4, "2 0 1024 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 512 1 1 4 4096 2097152 2097152 0 1024 512 1 1 4 4096 2097152 2097152 node_35" },
    { "inkling-ub512.txt", 5, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-ub512.txt", 6, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-ub512.txt", 7, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-ub512.txt", 8, "2 0 2304 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 9216 4718592 4718592 0 2304 512 1 1 4 9216 4718592 4718592 node_85" },
    { "inkling-ub512.txt", 9, "2 0 2304 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 9216 4718592 4718592 0 2304 512 1 1 4 73728 37748736 37748736 node_130" },
    { "inkling-ub512.txt", 10, "2 0 2304 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 73728 37748736 37748736 0 2304 512 1 1 4 73728 37748736 37748736 node_129" },
    { "inkling-ub512.txt", 224, "77 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub512.txt", 225, "77 0 1024 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 515 1024 1 1 4 2060 2109440 2109440 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub512.txt", 226, "77 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-ub512.txt", 227, "77 0 2304 512 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 515 2304 1 1 4 2060 4746240 4746240 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-ub1024.txt", 1, "2 0 128 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub1024.txt", 2, "2 0 128 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1024 1 1 4 512 524288 524288 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub1024.txt", 3, "2 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-ub1024.txt", 4, "2 0 1024 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1024 1 1 4 4096 4194304 4194304 0 1024 1024 1 1 4 4096 4194304 4194304 node_35" },
    { "inkling-ub1024.txt", 5, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-ub1024.txt", 6, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-ub1024.txt", 7, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-ub1024.txt", 8, "2 0 2304 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 9216 9437184 9437184 0 2304 1024 1 1 4 9216 9437184 9437184 node_85" },
    { "inkling-ub1024.txt", 9, "2 0 2304 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 9216 9437184 9437184 0 2304 1024 1 1 4 73728 75497472 75497472 node_130" },
    { "inkling-ub1024.txt", 10, "2 0 2304 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 73728 75497472 75497472 0 2304 1024 1 1 4 73728 75497472 75497472 node_129" },
    { "inkling-ub1024.txt", 224, "77 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub1024.txt", 225, "77 0 1024 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1027 1024 1 1 4 4108 4206592 4206592 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub1024.txt", 226, "77 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-ub1024.txt", 227, "77 0 2304 1024 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1027 2304 1 1 4 4108 9464832 9464832 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-ub2048.txt", 1, "2 0 128 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub2048.txt", 2, "2 0 128 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 2048 1 1 4 512 1048576 1048576 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-ub2048.txt", 3, "2 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-ub2048.txt", 4, "2 0 1024 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 2048 1 1 4 4096 8388608 8388608 0 1024 2048 1 1 4 4096 8388608 8388608 node_35" },
    { "inkling-ub2048.txt", 5, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-ub2048.txt", 6, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-ub2048.txt", 7, "2 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-ub2048.txt", 8, "2 0 2304 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 9216 18874368 18874368 0 2304 2048 1 1 4 9216 18874368 18874368 node_85" },
    { "inkling-ub2048.txt", 9, "2 0 2304 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 9216 18874368 18874368 0 2304 2048 1 1 4 73728 150994944 150994944 node_130" },
    { "inkling-ub2048.txt", 10, "2 0 2304 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 73728 150994944 150994944 0 2304 2048 1 1 4 73728 150994944 150994944 node_129" },
    { "inkling-ub2048.txt", 224, "77 0 1024 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub2048.txt", 225, "77 0 1024 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2051 1024 1 1 4 8204 8400896 8400896 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-ub2048.txt", 226, "77 0 2304 1 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-ub2048.txt", 227, "77 0 2304 2048 1 1 16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2051 2304 1 1 4 8204 18902016 18902016 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub512.txt", 1, "2 0 128 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub512.txt", 2, "2 0 128 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 512 1 1 4 512 262144 262144 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub512.txt", 3, "2 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-q8kv-ub512.txt", 4, "2 0 1024 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 512 1 1 4 4096 2097152 2097152 0 1024 512 1 1 4 4096 2097152 2097152 node_35" },
    { "inkling-q8kv-ub512.txt", 5, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-q8kv-ub512.txt", 6, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-q8kv-ub512.txt", 7, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-q8kv-ub512.txt", 8, "2 0 2304 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 9216 4718592 4718592 0 2304 512 1 1 4 9216 4718592 4718592 node_85" },
    { "inkling-q8kv-ub512.txt", 9, "2 0 2304 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 9216 4718592 4718592 0 2304 512 1 1 4 73728 37748736 37748736 node_130" },
    { "inkling-q8kv-ub512.txt", 10, "2 0 2304 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 512 1 1 4 73728 37748736 37748736 0 2304 512 1 1 4 73728 37748736 37748736 node_129" },
    { "inkling-q8kv-ub512.txt", 224, "77 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub512.txt", 225, "77 0 1024 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 515 1024 1 1 4 2060 2109440 2109440 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub512.txt", 226, "77 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub512.txt", 227, "77 0 2304 512 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 515 2304 1 1 4 2060 4746240 4746240 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub1024.txt", 1, "2 0 128 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub1024.txt", 2, "2 0 128 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1024 1 1 4 512 524288 524288 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub1024.txt", 3, "2 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-q8kv-ub1024.txt", 4, "2 0 1024 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1024 1 1 4 4096 4194304 4194304 0 1024 1024 1 1 4 4096 4194304 4194304 node_35" },
    { "inkling-q8kv-ub1024.txt", 5, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-q8kv-ub1024.txt", 6, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-q8kv-ub1024.txt", 7, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-q8kv-ub1024.txt", 8, "2 0 2304 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 9216 9437184 9437184 0 2304 1024 1 1 4 9216 9437184 9437184 node_85" },
    { "inkling-q8kv-ub1024.txt", 9, "2 0 2304 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 9216 9437184 9437184 0 2304 1024 1 1 4 73728 75497472 75497472 node_130" },
    { "inkling-q8kv-ub1024.txt", 10, "2 0 2304 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1024 1 1 4 73728 75497472 75497472 0 2304 1024 1 1 4 73728 75497472 75497472 node_129" },
    { "inkling-q8kv-ub1024.txt", 224, "77 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub1024.txt", 225, "77 0 1024 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1027 1024 1 1 4 4108 4206592 4206592 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub1024.txt", 226, "77 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub1024.txt", 227, "77 0 2304 1024 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1027 2304 1 1 4 4108 9464832 9464832 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub2048.txt", 1, "2 0 128 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 1 1 1 4 512 512 512 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub2048.txt", 2, "2 0 128 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 128 2048 1 1 4 512 1048576 1048576 0 128 1 1 1 4 512 512 512 ffn_moe_probs_biased-0" },
    { "inkling-q8kv-ub2048.txt", 3, "2 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 1 1 1 4 4096 4096 4096 0 1024 1 1 1 4 4096 4096 4096 node_35" },
    { "inkling-q8kv-ub2048.txt", 4, "2 0 1024 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 1024 2048 1 1 4 4096 8388608 8388608 0 1024 2048 1 1 4 4096 8388608 8388608 node_35" },
    { "inkling-q8kv-ub2048.txt", 5, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 9216 9216 9216 node_85" },
    { "inkling-q8kv-ub2048.txt", 6, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 9216 9216 9216 0 2304 1 1 1 4 73728 73728 73728 node_129" },
    { "inkling-q8kv-ub2048.txt", 7, "2 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 1 1 1 4 73728 73728 73728 0 2304 1 1 1 4 73728 73728 73728 node_128" },
    { "inkling-q8kv-ub2048.txt", 8, "2 0 2304 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 9216 18874368 18874368 0 2304 2048 1 1 4 9216 18874368 18874368 node_85" },
    { "inkling-q8kv-ub2048.txt", 9, "2 0 2304 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 9216 18874368 18874368 0 2304 2048 1 1 4 73728 150994944 150994944 node_130" },
    { "inkling-q8kv-ub2048.txt", 10, "2 0 2304 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2304 2048 1 1 4 73728 150994944 150994944 0 2304 2048 1 1 4 73728 150994944 150994944 node_129" },
    { "inkling-q8kv-ub2048.txt", 224, "77 0 1024 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 1024 1 1 4 16 16384 16384 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub2048.txt", 225, "77 0 1024 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2051 1024 1 1 4 8204 8400896 8400896 0 4 1024 1 1 4 16 16384 16384 node_33" },
    { "inkling-q8kv-ub2048.txt", 226, "77 0 2304 1 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 4 2304 1 1 4 16 36864 36864 0 4 2304 1 1 4 16 36864 36864 node_83" },
    { "inkling-q8kv-ub2048.txt", 227, "77 0 2304 2048 1 1 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 2 0 2051 2304 1 1 4 8204 18902016 18902016 0 4 2304 1 1 4 16 36864 36864 node_83" },
};

static const fixture_line * find_line(const char * file, int line) {
    for (const fixture_line & f : k_fixture_lines) {
        if (std::strcmp(f.file, file) == 0 && f.line == line) {
            return &f;
        }
    }
    return nullptr;
}

// one parsed export line: its result and its sources as zero-initialised ggml_tensors
struct exp_line {
    ggml_tensor out;
    ggml_tensor src[GGML_MAX_SRC];
    int n_src = 0;
};

// op type ne[4] n_params params... n_src { type ne[4] nb[4] } name
static bool parse_export_line(const char * text, exp_line * e) {
    std::istringstream in(text);
    std::vector<std::string> t;
    for (std::string s; in >> s; ) {
        t.push_back(s);
    }

    size_t k = 0;
    if (t.size() < 7) {
        return false;
    }
    k++;   // the op field (2 for ADD, 77 for SSM_CONV in the older tree's enum); the line's identity is the caller's
    const int type = std::atoi(t[k++].c_str());
    int64_t ne[4];
    for (int d = 0; d < 4; ++d) {
        ne[d] = std::atoll(t[k++].c_str());
    }
    const int n_params = std::atoi(t[k++].c_str());
    if (n_params < 0 || t.size() < k + (size_t) n_params + 1) {
        return false;
    }
    k += (size_t) n_params;
    const int n_src = std::atoi(t[k++].c_str());
    if (n_src < 0 || n_src > GGML_MAX_SRC) {
        return false;
    }
    for (int i = 0; i < n_src; ++i) {
        if (t.size() < k + 9) {   // type, ne[4], nb[4]
            return false;
        }
        e->src[i].type = (ggml_type) std::atoi(t[k++].c_str());
        for (int d = 0; d < 4; ++d) {
            e->src[i].ne[d] = std::atoll(t[k++].c_str());
        }
        for (int d = 0; d < 4; ++d) {
            e->src[i].nb[d] = (size_t) std::atoll(t[k++].c_str());
        }
    }
    // the name, once a line; these lines' names are one token
    if (t.size() <= k) {
        return false;
    }
    k++;

    e->n_src = n_src;
    e->out.type = (ggml_type) type;
    for (int d = 0; d < 4; ++d) {
        e->out.ne[d] = ne[d];
    }
    // the export carries no nb for the result: an ADD's and a conv's result is a fresh contiguous tensor
    e->out.nb[0] = 4;
    for (int d = 1; d < 4; ++d) {
        e->out.nb[d] = e->out.nb[d - 1] * (size_t) e->out.ne[d - 1];
    }
    for (int i = 0; i < n_src; ++i) {
        e->out.src[i] = &e->src[i];
    }
    return true;
}

// the eleven shape calls of T-R: which conv line, which ADD line, the ADD's source that stands as the
// residual (the coordinator's pairing by shape), and the refusal expected (null = accepted)
struct conv_add_row {
    int conv_line;
    int add_line;
    int residual_src;
    const char * expect;
};
static const conv_add_row k_rows[] = {
    { 224,  3, 0, nullptr },
    { 225,  4, 0, nullptr },
    { 226,  5, 0, nullptr },
    { 226,  6, 1, nullptr },
    { 226,  7, 0, nullptr },
    { 227,  8, 0, nullptr },
    { 227,  9, 1, "layout" },
    { 227, 10, 0, "layout" },
    { 225,  8, 0, "residual-shape" },
    { 227,  2, 0, "residual-shape" },
    { 225,  3, 0, "residual-shape" },
};

// T-R: the shape rule on the six files' export lines, 11 calls a file
static void test_shape_rule() {
    static const char * files[] = {
        "inkling-ub512.txt", "inkling-ub1024.txt", "inkling-ub2048.txt",
        "inkling-q8kv-ub512.txt", "inkling-q8kv-ub1024.txt", "inkling-q8kv-ub2048.txt",
    };
    for (const char * file : files) {
        for (const conv_add_row & r : k_rows) {
            const fixture_line * fc = find_line(file, r.conv_line);
            const fixture_line * fa = find_line(file, r.add_line);
            exp_line conv{}, add{};
            char what[512];
            if (fc == nullptr || fa == nullptr) {
                std::snprintf(what, sizeof what, "T-R %s line %d or line %d: the fixture line is missing",
                              file, r.conv_line, r.add_line);
                CHECK(false, what);
                continue;
            }
            if (!parse_export_line(fc->text, &conv) || !parse_export_line(fa->text, &add)) {
                std::snprintf(what, sizeof what, "T-R %s line %d or line %d: the export line does not parse",
                              file, r.conv_line, r.add_line);
                CHECK(false, what);
                continue;
            }
            const ggml_tensor * residual = &add.src[r.residual_src];
            const char * got = ggml_cl_conv_add_shape_refuse(&conv.out, &add.out, residual);
            const bool ok = r.expect == nullptr ? got == nullptr
                                                : (got != nullptr && std::strcmp(got, r.expect) == 0);
            std::snprintf(what, sizeof what,
                          "T-R %s conv line %d / ADD line %d (residual src%d): expected %s, got %s",
                          file, r.conv_line, r.add_line, r.residual_src,
                          r.expect != nullptr ? r.expect : "accepted",
                          got != nullptr ? got : "accepted");
            CHECK(ok, what);
        }
    }
}

// one product-built graph: the leaves, the conv, the reshape of it, and the graph
struct chain {
    ggml_context * ctx      = nullptr;
    ggml_cgraph  * gf       = nullptr;
    ggml_tensor  * cur      = nullptr;
    ggml_tensor  * past     = nullptr;
    ggml_tensor  * w        = nullptr;
    ggml_tensor  * x        = nullptr;
    ggml_tensor  * conv     = nullptr;
    ggml_tensor  * reshaped = nullptr;
    ggml_tensor  * residual = nullptr;
    int            i_conv   = -1;
    ggml_tensor  * add      = nullptr;   // 0442: the dynamic site's ADD of the conv and the first term
    ggml_tensor  * out      = nullptr;   // 0442: the site's result (the SCALE)
};

static ggml_context * new_ctx() {
    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * 256 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_init(p);
}

static int find_node(const ggml_cgraph * gf, const ggml_tensor * t) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

// the leaves and x of convolve (src/models/inkling2.cpp:303-310), reused by every graph below
static void build_leaves(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.cur  = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T * S);
    c.past = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, n_conv - 1, C, S);   // :307's view, taken as a leaf
    c.w    = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv, C);
    c.x    = ggml_concat(c.ctx, c.past, ggml_transpose(c.ctx, ggml_reshape_3d(c.ctx, c.cur, C, T, S)), 0);
}

// the no-tap chain: conv (:314), its reshape (:315), the add of cur and the reshape (:335), the scale
static void build_base(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * res = ggml_scale(c.ctx, ggml_add(c.ctx, c.cur, c.reshaped), 1.0f / sqrtf((float) n_conv + 1.0f));
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, res);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = c.cur;
}

// the dynamic taps (src/models/inkling2.cpp:317-333) on the reshaped conv output, as the product builds them
static void build_dyn(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv, int64_t n_heads) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * dyn = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv * n_heads, T);
    ggml_tensor * d3  = ggml_reshape_3d(c.ctx, dyn, n_conv, n_heads, T);
    ggml_tensor * out = c.reshaped;
    for (int64_t lag = 0; lag < n_conv; ++lag) {
        ggml_tensor * tap    = ggml_view_3d(c.ctx, d3, 1, n_heads, T, d3->nb[1], d3->nb[2], (size_t) lag * d3->nb[0]);
        ggml_tensor * window = ggml_view_3d(c.ctx, c.x, T, C, S, c.x->nb[1], c.x->nb[2], (size_t) (n_conv - 1 - lag) * c.x->nb[0]);
        window = ggml_cont(c.ctx, ggml_transpose(c.ctx, window));
        window = ggml_reshape_3d(c.ctx, window, C / n_heads, n_heads, T);
        ggml_tensor * term = ggml_reshape_2d(c.ctx, ggml_mul(c.ctx, window, tap), C, T * S);
        out = ggml_add(c.ctx, out, term);
        if (lag == 0) {
            c.residual = term;   // 0442: the first term is the fused ADD's residual
            c.add      = out;
        }
    }
    ggml_tensor * res = ggml_scale(c.ctx, ggml_add(c.ctx, c.cur, out), 1.0f / sqrtf(2.0f * (float) n_conv + 1.0f));
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, res);
    c.i_conv   = find_node(c.gf, c.conv);
    c.out      = res;
}

// 0442: Inkling 2's dynamic-tap site as convolve() builds it (src/models/inkling2.cpp): the past a view of the
// recurrent history [n_conv - 1, ch_state, S] at the site's channel offset, x the concat of the past and the
// transposed 3-D reshape of cur, the taps' input a [n_conv * n_heads, T * S] tensor; the conv, its 2-D
// reshape, a term a lag added to it, the add of cur and the scale 1/sqrt(2 n_conv + 1). The data context
// variant (T-M) allocates no graph of its own: the caller builds it.
static void build_ink_site_in(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv, int64_t n_heads,
                              int64_t ch_state, int64_t offset) {
    ggml_tensor * history = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, n_conv - 1, ch_state, S);
    ggml_set_name(history, "history");
    c.cur  = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T * S);
    ggml_set_name(c.cur, "cur");
    c.w    = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv, C);
    ggml_set_name(c.w, "w");
    ggml_tensor * dynamic = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv * n_heads, T * S);
    ggml_set_name(dynamic, "dynamic");
    c.past = ggml_view_3d(c.ctx, history, n_conv - 1, C, S, history->nb[1], history->nb[2], offset * history->nb[1]);
    c.x    = ggml_concat(c.ctx, c.past, ggml_transpose(c.ctx, ggml_reshape_3d(c.ctx, c.cur, C, T, S)), 0);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * d3  = ggml_reshape_3d(c.ctx, dynamic, n_conv, n_heads, T * S);
    ggml_tensor * out = c.reshaped;
    for (int64_t lag = 0; lag < n_conv; ++lag) {
        ggml_tensor * tap    = ggml_view_3d(c.ctx, d3, 1, n_heads, T * S, d3->nb[1], d3->nb[2], (size_t) lag * d3->nb[0]);
        ggml_tensor * window = ggml_view_3d(c.ctx, c.x, T, C, S, c.x->nb[1], c.x->nb[2], (size_t) (n_conv - 1 - lag) * c.x->nb[0]);
        window = ggml_cont(c.ctx, ggml_transpose(c.ctx, window));
        window = ggml_reshape_3d(c.ctx, window, C / n_heads, n_heads, T * S);
        ggml_tensor * term = ggml_reshape_2d(c.ctx, ggml_mul(c.ctx, window, tap), C, T * S);
        out = ggml_add(c.ctx, out, term);
        if (lag == 0) {
            c.residual = term;
            c.add      = out;
        }
    }
    c.out = ggml_scale(c.ctx, ggml_add(c.ctx, c.cur, out), 1.0f / sqrtf(2.0f * (float) n_conv + 1.0f));
}

static void build_ink_site(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv, int64_t n_heads,
                           int64_t ch_state, int64_t offset) {
    c.ctx = new_ctx();
    build_ink_site_in(c, C, T, S, n_conv, n_heads, ch_state, offset);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, c.out);
    c.i_conv = find_node(c.gf, c.conv);
}

// 0442: the base chain with `n_between` nodes built between the RESHAPE and the ADD (expanded there before the
// ADD): `cont` a chain of CONTs of a leaf (liftable; the last one the residual), `softmax` one SOFT_MAX of a leaf
// (not liftable), `conv` a CONT of the conv itself (liftable, a second use of the conv), `reshape` 0261's twin
// form: the ADD reads a CONT of the RESHAPE
static void build_between(chain & c, int64_t C, int64_t T, int64_t n_conv, const char * kind, int n_between) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, 1, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, c.reshaped);
    ggml_tensor * r = c.cur;
    ggml_tensor * link = c.reshaped;
    if (std::strcmp(kind, "cont") == 0) {
        r = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        for (int k = 0; k < n_between; ++k) {
            r = ggml_cont(c.ctx, r);
        }
        ggml_build_forward_expand(c.gf, r);
    } else if (std::strcmp(kind, "softmax") == 0) {
        r = ggml_soft_max(c.ctx, ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T));
        ggml_build_forward_expand(c.gf, r);
    } else if (std::strcmp(kind, "conv") == 0) {
        ggml_build_forward_expand(c.gf, ggml_cont(c.ctx, c.conv));
    } else if (std::strcmp(kind, "reshape") == 0) {
        link = ggml_cont(c.ctx, c.reshaped);
    }
    c.add = ggml_add(c.ctx, r, link);
    c.out = ggml_scale(c.ctx, c.add, 1.0f / sqrtf((float) n_conv + 1.0f));
    ggml_build_forward_expand(c.gf, c.out);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = r;
}

// the bias graph of test_ssm_conv_bias_silu: conv, then add(conv, b) with b [C], no reshape in between
static void build_bias(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv = ggml_ssm_conv(c.ctx, c.x, c.w);
    ggml_tensor * b   = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, C);
    ggml_tensor * add = ggml_add(c.ctx, c.conv, b);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, add);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = b;
}

// conv followed by a SILU: nothing to fuse
static void build_silu(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv = ggml_ssm_conv(c.ctx, c.x, c.w);
    ggml_tensor * u = ggml_silu(c.ctx, c.conv);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, u);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = nullptr;
}

// the add's operands swapped: add(out, cur) on the reshaped conv output
static void build_swap(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * add = ggml_add(c.ctx, c.reshaped, c.cur);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, add);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = c.cur;
}

// the residual off F32: the product's chain with a half-precision residual (the type clause)
static void build_type(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * r   = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, C, T * S);
    ggml_tensor * add = ggml_add(c.ctx, c.reshaped, r);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, add);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = r;
}

// a non-contiguous ADD: the ADD in place onto a strided residual view, so its own output inherits the
// stride (clause 4's `add` and `residual`; the ADD's output is a dup or a view of its first source)
static void build_add_layout(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    ggml_tensor * big = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C + 1, T * S);
    ggml_tensor * r   = ggml_view_2d(c.ctx, big, C, T * S, (size_t) (C + 1) * 4, 0);
    ggml_tensor * add = ggml_add_inplace(c.ctx, r, c.reshaped);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, add);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = r;
}

// the product's graph with the conv's COMPUTE flag cleared (step 1's flag clause)
static void build_compute(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    build_base(c, C, T, S, n_conv);
    c.conv->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
}

// the reshape's (and its view source the conv's) output requested (the OUTPUT clause of uses)
static void build_output(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    build_base(c, C, T, S, n_conv);
    ggml_set_output(c.reshaped);
}

// a second use of the RESHAPE (the reshape's use-count clause of uses)
static void build_uses_reshape(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    build_base(c, C, T, S, n_conv);
    ggml_build_forward_expand(c.gf, ggml_sqr(c.ctx, c.reshaped));
}

// a VIEW where the product has its RESHAPE: a RESHAPE is accepted, a VIEW is not
static void build_view(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv = ggml_ssm_conv(c.ctx, c.x, c.w);
    ggml_tensor * v   = ggml_view_2d(c.ctx, c.conv, C, T * S, c.conv->nb[1], 0);
    ggml_tensor * add = ggml_add(c.ctx, c.cur, v);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, add);
    c.i_conv   = find_node(c.gf, c.conv);
    c.residual = c.cur;
}

// the conv as the graph's last node: no ADD follows (step 3's past-the-graph case)
static void build_last_conv(chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx = new_ctx();
    build_leaves(c, C, T, S, n_conv);
    c.conv = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, c.conv);
    c.i_conv = find_node(c.gf, c.conv);
}

static bool plan_matches(ggml_cl_conv_add_plan p, int verdict, int iv, int ia,
                         const ggml_tensor * res, const char * why) {
    if (p.verdict != verdict || p.i_view != iv || p.i_add != ia || p.residual != res) {
        return false;
    }
    if (why == nullptr) {
        return p.reason == nullptr;
    }
    return p.reason != nullptr && std::strcmp(p.reason, why) == 0;
}

static void check_plan(const char * label, ggml_cl_conv_add_plan p, int verdict, int iv, int ia,
                       const ggml_tensor * res, const char * res_name, const char * why, bool scale_behind) {
    const bool ok = scale_behind && plan_matches(p, verdict, iv, ia, res, why);
    char what[512];
    std::snprintf(what, sizeof what,
                  "T-G %s%s: expected verdict=%d i_view=%d i_add=%d residual=%s reason=%s; got verdict=%d "
                  "i_view=%d i_add=%d residual=%s reason=%s",
                  label, scale_behind ? "" : " (and the SCALE is not the fourth node)",
                  verdict, iv, ia, res_name, why != nullptr ? why : "none",
                  p.verdict, p.i_view, p.i_add, p.residual != nullptr ? res_name : "null",
                  p.reason != nullptr ? p.reason : "none");
    CHECK(ok, what);
}

// T-G: the match on product-built graphs and its five variants
static void test_match() {
    for (int64_t C : { 1024, 2304 }) {
        for (int64_t T : { 1, 512, 1024 }) {
            for (int64_t S : { 1, 2 }) {
                chain c;
                build_base(c, C, T, S, 4);
                char label[128];
                std::snprintf(label, sizeof label, "C=%d T=%d S=%d", (int) C, (int) T, (int) S);
                if (c.i_conv < 0) {
                    CHECK(false, "T-G: the conv is in the graph");
                    ggml_free(c.ctx);
                    continue;
                }
                const ggml_cl_conv_add_plan p = ggml_cl_conv_add_match(c.gf, c.i_conv);
                const bool scale_behind = S == 1 ? c.gf->nodes[c.i_conv + 3]->op == GGML_OP_SCALE : true;
                if (S == 1) {
                    check_plan(label, p, GGML_CL_CONV_ADD_FUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", nullptr, scale_behind);
                } else {
                    check_plan(label, p, GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", "n-seqs", scale_behind);
                }
                ggml_free(c.ctx);
            }
        }
    }

    {
        chain c;
        build_dyn(c, 1024, 1024, 1, 4, 8);
        // 0442: the first term's nodes between the RESHAPE and the ADD are lifted (before 0442: `not-adjacent`)
        if (c.i_conv < 0) { CHECK(false, "T-G dyn: the conv is in the graph"); }
        else { check_plan("dyn C=1024 T=1024 S=1 taps=4 heads=8", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_FUSE, c.i_conv + 1, find_node(c.gf, c.add), c.residual, "term 0", nullptr, true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_base(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G uses: the conv is in the graph"); }
        else {
            ggml_build_forward_expand(c.gf, ggml_sqr(c.ctx, c.conv));
            check_plan("uses C=1024 T=1024 S=1 plus sqr(conv)", ggml_cl_conv_add_match(c.gf, c.i_conv),
                       GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", "uses", true);
        }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_bias(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G bias: the conv is in the graph"); }
        else { check_plan("bias C=1024 T=1024 S=1 b=[C]", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, -1, c.i_conv + 1, c.residual, "b", "residual-shape", true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_silu(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G silu: the conv is in the graph"); }
        else { check_plan("silu C=1024 T=1024 S=1", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_NONE, -1, -1, c.residual, "null", nullptr, true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_swap(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G swap: the conv is in the graph"); }
        else { check_plan("swap C=1024 T=1024 S=1 add(out,cur)", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_FUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", nullptr, true); }
        ggml_free(c.ctx);
    }

    // the clause variants: one graph a clause, with the mutation of the rule that reds exactly it
    {
        chain c;
        build_type(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G type: the conv is in the graph"); }
        else { check_plan("type C=1024 T=1024 S=1 residual F16", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "F16 residual", "type", true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_add_layout(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G add-layout: the conv is in the graph"); }
        else { check_plan("add-layout C=1024 T=1024 S=1 add in place onto a strided view", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "strided view", "layout", true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_compute(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G compute: the conv is in the graph"); }
        else { check_plan("compute C=1024 T=1024 S=1 conv's COMPUTE flag cleared", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_NONE, -1, -1, nullptr, "null", nullptr, true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_output(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G output: the conv is in the graph"); }
        else { check_plan("output C=1024 T=1024 S=1 reshape's output requested", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", "uses", true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_uses_reshape(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G uses-reshape: the conv is in the graph"); }
        else { check_plan("uses-reshape C=1024 T=1024 S=1 reshape used twice", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, c.i_conv + 2, c.residual, "cur", "uses", true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_view(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G view: the conv is in the graph"); }
        else { check_plan("view C=1024 T=1024 S=1 a VIEW where the RESHAPE is", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_NONE, -1, -1, nullptr, "null", nullptr, true); }
        ggml_free(c.ctx);
    }
    {
        chain c;
        build_last_conv(c, 1024, 1024, 1, 4);
        if (c.i_conv < 0) { CHECK(false, "T-G last-conv: the conv is in the graph"); }
        else { check_plan("last-conv C=1024 T=1024 S=1 the conv is the graph's last node", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_NONE, -1, -1, nullptr, "null", nullptr, true); }
        ggml_free(c.ctx);
    }
}

// 0442 T-L: Inkling 2 Mini's dynamic-tap sites as convolve() builds them, and the controls that stay refused
static void test_lift() {
    static const ggml_op k_lifted[8] = {
        GGML_OP_VIEW, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_RESHAPE,   // the first window, contiguous
        GGML_OP_RESHAPE, GGML_OP_VIEW,                                     // the taps' 3-D reshape, the first tap
        GGML_OP_MUL, GGML_OP_RESHAPE,                                      // the term, flat
    };
    // the K site (channel offset 0) and the V site (1024) of the history row K, V, attention-post, FFN-post:
    // 2 x 1024 + 2 x 2304 = 6656 channels; 1 row (decode), 4 (a verify step: the token and three drafts), 16, 1024
    for (int64_t offset : { 0, 1024 }) {
        for (int64_t T : { 1, 4, 16, 1024 }) {
            chain c;
            build_ink_site(c, 1024, T, 1, 4, 8, 6656, offset);
            char label[160];
            std::snprintf(label, sizeof label, "L ink site offset=%d C=1024 T=%d S=1 taps=4 heads=8", (int) offset, (int) T);
            if (c.i_conv < 0) {
                CHECK(false, "T-L: the conv is in the graph");
                ggml_free(c.ctx);
                continue;
            }
            const int i_add = find_node(c.gf, c.add);
            const ggml_cl_conv_add_plan p = ggml_cl_conv_add_match(c.gf, c.i_conv);
            check_plan(label, p, GGML_CL_CONV_ADD_FUSE, c.i_conv + 1, i_add, c.residual, "term 0", nullptr, true);
            bool lifted_ok = i_add - (c.i_conv + 1) - 1 == 8 && c.gf->nodes[i_add - 1] == c.residual;
            for (int k = c.i_conv + 2; lifted_ok && k < i_add; ++k) {
                const ggml_tensor * h = c.gf->nodes[k];
                lifted_ok = h->op == k_lifted[k - c.i_conv - 2] && !ggml_cl_conv_add_reads(h, c.conv) &&
                            !ggml_cl_conv_add_reads(h, c.reshaped);
            }
            char what[400];
            std::snprintf(what, sizeof what, "T-%s: the eight lifted nodes are the first term's (VIEW TRANSPOSE CONT "
                          "RESHAPE RESHAPE VIEW MUL RESHAPE), none reads the conv or its RESHAPE, the last is the residual", label);
            CHECK(lifted_ok, what);
            ggml_free(c.ctx);
        }
    }
    {
        chain c;
        build_ink_site(c, 1024, 4, 2, 4, 8, 6656, 0);
        if (c.i_conv < 0) { CHECK(false, "T-L n-seqs: the conv is in the graph"); }
        else { check_plan("L ink site C=1024 T=4 S=2 (two streams)", ggml_cl_conv_add_match(c.gf, c.i_conv),
                          GGML_CL_CONV_ADD_REFUSE, c.i_conv + 1, find_node(c.gf, c.add), c.residual, "term 0", "n-seqs", true); }
        ggml_free(c.ctx);
    }
    struct between_case {
        const char * kind;
        int          n;
        int          verdict;
        bool         found;    // whether the plan names the ADD
        const char * why;
    };
    static const between_case k_between[] = {
        { "cont",    GGML_CL_CONV_ADD_LIFT_MAX,     GGML_CL_CONV_ADD_FUSE,   true,  nullptr        },
        { "cont",    GGML_CL_CONV_ADD_LIFT_MAX + 1, GGML_CL_CONV_ADD_REFUSE, false, "not-adjacent" },
        { "softmax", 1,                             GGML_CL_CONV_ADD_REFUSE, false, "not-adjacent" },
        { "conv",    1,                             GGML_CL_CONV_ADD_REFUSE, true,  "uses"         },
        { "reshape", 1,                             GGML_CL_CONV_ADD_REFUSE, false, "not-adjacent" },
    };
    for (const between_case & b : k_between) {
        chain c;
        build_between(c, 1024, 4, 4, b.kind, b.n);
        char label[160];
        std::snprintf(label, sizeof label, "L between=%s x%d C=1024 T=4 S=1", b.kind, b.n);
        if (c.i_conv < 0) {
            CHECK(false, "T-L between: the conv is in the graph");
        } else {
            check_plan(label, ggml_cl_conv_add_match(c.gf, c.i_conv), b.verdict, c.i_conv + 1,
                       b.found ? find_node(c.gf, c.add) : -1, b.found ? c.residual : nullptr,
                       b.found ? "the ADD's other source" : "null", b.why, true);
        }
        ggml_free(c.ctx);
    }
}

// 0442 T-M: the dispatch's order replayed on the CPU backend. One context holds every tensor at its own address
// (no reuse), so an order can be recomputed in place: every computed tensor is poisoned (all bits set, a NaN)
// before a run, and a node that ran before what it reads reads the poison.
static void fill_lcg(ggml_tensor * t, uint32_t seed) {
    std::vector<float> v((size_t) ggml_nelements(t));
    uint32_t s = seed;
    for (float & f : v) {
        s = s * 1664525u + 1013904223u;
        f = (float) ((int32_t) (s >> 8) - (1 << 23)) / (float) (1 << 23);
    }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

static bool view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE;
}

static std::vector<uint8_t> bytes_of(const ggml_tensor * t) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    return b;
}

static void test_replay() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu == nullptr) {
        CHECK(false, "T-M: the CPU backend starts");
        return;
    }
    for (int64_t T : { 1, 4 }) {
        chain c;
        ggml_init_params ip = {
            /* .mem_size   = */ ggml_tensor_overhead() * 256 + ggml_graph_overhead() * 6,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        c.ctx = ggml_init(ip);
        build_ink_site_in(c, 1024, T, 1, 4, 8, 6656, 1024);
        c.gf = ggml_new_graph(c.ctx);
        ggml_build_forward_expand(c.gf, c.out);
        c.i_conv = find_node(c.gf, c.conv);
        char label[96];
        std::snprintf(label, sizeof label, "ink site V offset C=1024 T=%d S=1", (int) T);
        const ggml_cl_conv_add_plan p = c.i_conv >= 0 ? ggml_cl_conv_add_match(c.gf, c.i_conv)
                                                      : ggml_cl_conv_add_plan{ -1, -1, -1, nullptr, nullptr };
        if (p.verdict != GGML_CL_CONV_ADD_FUSE || p.i_view != c.i_conv + 1 || p.i_add <= p.i_view + 1) {
            char what[160];
            std::snprintf(what, sizeof what, "T-M %s: the plan lifts nodes (verdict %d, i_view %d, i_add %d)",
                          label, p.verdict, p.i_view, p.i_add);
            CHECK(false, what);
            ggml_free(c.ctx);
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c.ctx, cpu);
        fill_lcg(c.past->view_src, 11u);
        fill_lcg(c.cur, 12u);
        fill_lcg(c.w, 13u);
        fill_lcg(c.residual->src[0]->src[1]->src[0]->src[0], 14u);   // the taps' input: term <- MUL <- tap <- d3 <- dynamic

        std::vector<ggml_tensor *> order0(c.gf->nodes, c.gf->nodes + c.gf->n_nodes);
        auto run = [&](const std::vector<ggml_tensor *> & order) {
            for (ggml_tensor * t : order) {
                if (!view_op(t)) {
                    std::vector<uint8_t> poison(ggml_nbytes(t), 0xFF);
                    ggml_backend_tensor_set(t, poison.data(), 0, poison.size());
                }
            }
            ggml_cgraph * g = ggml_new_graph(c.ctx);
            for (ggml_tensor * t : order) {
                ggml_graph_add_node(g, t);
            }
            ggml_backend_graph_compute(cpu, g);
        };
        run(order0);
        const std::vector<uint8_t> ref_add = bytes_of(c.add), ref_out = bytes_of(c.out);

        // the dispatch's order: the lifted nodes (i_view, i_add) ahead of the conv, then the conv, its RESHAPE and
        // the ADD; the control moves the ADD ahead of the conv as well, which reads the conv before it ran
        for (int control = 0; control < 2; ++control) {
            std::vector<ggml_tensor *> order;
            for (int k = 0; k < c.i_conv; ++k) {
                order.push_back(order0[k]);
            }
            for (int k = p.i_view + 1; k < p.i_add; ++k) {
                order.push_back(order0[k]);
            }
            if (control) {
                order.push_back(order0[p.i_add]);
            }
            order.push_back(order0[c.i_conv]);
            order.push_back(order0[p.i_view]);
            if (!control) {
                order.push_back(order0[p.i_add]);
            }
            for (int k = p.i_add + 1; k < (int) order0.size(); ++k) {
                order.push_back(order0[k]);
            }
            run(order);
            const bool same = bytes_of(c.add) == ref_add && bytes_of(c.out) == ref_out;
            char what[200];
            std::snprintf(what, sizeof what, "T-M %s: %s", label,
                          control ? "the control order (the ADD ahead of the conv) differs from the graph order, so the "
                                    "check can fail"
                                  : "the lifted order gives the graph order's bytes (the ADD and the site's result)");
            CHECK(control ? !same : same, what);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(c.ctx);
    }
    ggml_backend_free(cpu);
}

// 0442 T-A: the graph allocator's own addresses
static bool data_overlap(const ggml_tensor * x, const ggml_tensor * y) {
    const char * xd = (const char *) x->data;
    const char * yd = (const char *) y->data;
    return xd != nullptr && yd != nullptr && xd < yd + ggml_nbytes(y) && yd < xd + ggml_nbytes(x);
}

static bool has_launch(const ggml_tensor * t) {
    return t->op == GGML_OP_CONT || t->op == GGML_OP_MUL;
}

// the MoE combine's answer, as the test sets it, and the nodes it was asked about
static bool g_combine_takes = false;
static std::vector<const ggml_tensor *> g_combine_asked;
static bool combine_takes(const ggml_cgraph * cgraph, int i_mul) {
    g_combine_asked.push_back(cgraph->nodes[i_mul]);
    return g_combine_takes;
}

// the graph's nodes in the dispatch's order: the lifted ones (i_view, i_add) ahead of the conv
static std::vector<ggml_tensor *> lifted_order(const ggml_cgraph * gf, int i_conv, const ggml_cl_conv_add_plan & p) {
    std::vector<ggml_tensor *> order(gf->nodes, gf->nodes + i_conv);
    order.insert(order.end(), gf->nodes + p.i_view + 1, gf->nodes + p.i_add);
    order.insert(order.end(), gf->nodes + i_conv, gf->nodes + p.i_view + 1);
    order.insert(order.end(), gf->nodes + p.i_add, gf->nodes + gf->n_nodes);
    return order;
}

struct alloc_run {
    ggml_backend_t        cpu  = nullptr;
    ggml_backend_buffer_t own  = nullptr;   // the history and the weight
    ggml_gallocr_t        ga   = nullptr;
    std::vector<ggml_tensor *> leaves;

    // c.gf gets the allocator's addresses; the tensors in `kept` a buffer of their own first
    bool alloc(chain & c, std::vector<ggml_tensor *> kept) {
        cpu = ggml_backend_cpu_init();
        size_t size = 0;
        for (ggml_tensor * t : kept) {
            size += GGML_PAD(ggml_nbytes(t), 64) + 64;
        }
        own = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
        ggml_tallocr ta = ggml_tallocr_new(own);
        for (ggml_tensor * t : kept) {
            ggml_tallocr_alloc(&ta, t);
        }
        for (int k = 0; k < c.gf->n_leafs; ++k) {
            leaves.push_back(c.gf->leafs[k]);
            if (c.gf->leafs[k]->data == nullptr) {
                ggml_set_input(c.gf->leafs[k]);
            }
        }
        ggml_set_output(c.out);
        ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        return ggml_gallocr_alloc_graph(ga, c.gf);
    }

    // every computed tensor poisoned, then the leaves filled (they may share memory with a computed one), then the run
    std::vector<uint8_t> run(chain & c, const std::vector<ggml_tensor *> & order) {
        for (ggml_tensor * t : order) {
            if (!view_op(t)) {
                std::vector<uint8_t> poison(ggml_nbytes(t), 0xFF);
                ggml_backend_tensor_set(t, poison.data(), 0, poison.size());
            }
        }
        for (size_t k = 0; k < leaves.size(); ++k) {
            fill_lcg(leaves[k], 21u + (uint32_t) k);
        }
        ggml_cgraph * g = ggml_new_graph(c.ctx);
        for (ggml_tensor * t : order) {
            ggml_graph_add_node(g, t);
        }
        ggml_backend_graph_compute(cpu, g);
        return bytes_of(c.out);
    }

    ~alloc_run() {
        if (ga)  { ggml_gallocr_free(ga); }
        if (own) { ggml_backend_buffer_free(own); }
        if (cpu) { ggml_backend_free(cpu); }
    }
};

static ggml_context * replay_ctx() {
    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * 256 + ggml_graph_overhead() * 6,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_init(ip);
}

static void test_alloc() {
    for (int64_t offset : { 0, 1024 }) {
        for (int64_t T : { 1, 4, 16, 1024 }) {
            chain c;
            c.ctx = replay_ctx();
            build_ink_site_in(c, 1024, T, 1, 4, 8, 6656, offset);
            c.gf = ggml_new_graph(c.ctx);
            ggml_build_forward_expand(c.gf, c.out);
            c.i_conv = find_node(c.gf, c.conv);
            char label[96], what[320];
            std::snprintf(label, sizeof label, "T-A ink site offset=%d T=%d", (int) offset, (int) T);
            const ggml_cl_conv_add_plan p = c.i_conv >= 0 ? ggml_cl_conv_add_match(c.gf, c.i_conv)
                                                          : ggml_cl_conv_add_plan{ -1, -1, -1, nullptr, nullptr };
            {
                alloc_run a;
                if (p.verdict != GGML_CL_CONV_ADD_FUSE || p.i_add <= p.i_view + 1 || !a.alloc(c, { c.past->view_src, c.w })) {
                    std::snprintf(what, sizeof what, "%s: the plan lifts nodes and the allocator takes the graph (verdict %d)",
                                  label, p.verdict);
                    CHECK(false, what);
                    ggml_free(c.ctx);
                    continue;
                }
                // what the fused launch reads (the conv's sources, the residual) and writes (the ADD's result) against
                // what the lifted launches write before it. A lifted result nothing reads behind the ADD may lie
                // under the ADD's: the CONT, dead once the MUL has read it, does here.
                int launches = 0, over_src = 0, over_res = 0, under_add = 0;
                for (int k = p.i_view + 1; k < p.i_add; ++k) {
                    const ggml_tensor * h = c.gf->nodes[k];
                    if (!has_launch(h)) {
                        continue;
                    }
                    launches++;
                    over_src += data_overlap(h, c.conv->src[0]) || data_overlap(h, c.conv->src[1]);
                    if (data_overlap(h, c.add) && h->data != c.residual->data) {
                        for (int m = p.i_add + 1; m < c.gf->n_nodes; ++m) {
                            for (const ggml_tensor * s : c.gf->nodes[m]->src) {
                                under_add += s != nullptr && (s == h || s->view_src == h);
                            }
                        }
                    }
                    over_res += data_overlap(h, c.residual) && h->data != c.residual->data;
                }
                const bool add_ok = !data_overlap(c.add, c.conv->src[0]) && !data_overlap(c.add, c.conv->src[1]) &&
                                    (!data_overlap(c.add, c.residual) || c.add->data == c.residual->data);
                std::snprintf(what, sizeof what, "%s: of the %d lifted launches (2) none reaches the conv's sources (%d), the "
                              "residual only in place (%d), the ADD's result none still read (%d); the ADD's result reaches "
                              "nothing the fused launch reads but the residual in place (%d)", label, launches, over_src, over_res,
                              under_add, add_ok ? 1 : 0);
                CHECK(launches == 2 && over_src == 0 && over_res == 0 && under_add == 0 && add_ok, what);
                const char * why = ggml_cl_conv_add_lift_refuse(c.gf, c.i_conv, p, data_overlap, nullptr);
                std::snprintf(what, sizeof what, "%s: the lift rule accepts the allocator's addresses (%s)", label,
                              why != nullptr ? why : "null");
                CHECK(why == nullptr, what);
                const std::vector<uint8_t> ref = a.run(c, std::vector<ggml_tensor *>(c.gf->nodes, c.gf->nodes + c.gf->n_nodes));
                const std::vector<uint8_t> got = a.run(c, lifted_order(c.gf, c.i_conv, p));
                std::snprintf(what, sizeof what, "%s: the lifted order gives the graph order's bytes at the allocator's "
                              "addresses", label);
                CHECK(ref == got, what);
            }
            ggml_free(c.ctx);
        }
    }

    // `alias`: the conv and the first window are x's only readers, and the window is read once more behind the MUL, so
    // the MUL cannot take the window's memory and the allocator gives it x's
    {
        const int64_t C = 1024, T = 4, n_conv = 4, n_heads = 8;
        chain c;
        c.ctx = replay_ctx();
        ggml_tensor * history = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, n_conv - 1, C, 1);
        ggml_tensor * tap     = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, n_heads, T);
        c.cur  = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        c.w    = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv, C);
        c.x    = ggml_concat(c.ctx, history, ggml_transpose(c.ctx, c.cur), 0);
        c.conv = ggml_ssm_conv(c.ctx, c.x, c.w);
        c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T);
        ggml_tensor * window = ggml_view_3d(c.ctx, c.x, T, C, 1, c.x->nb[1], c.x->nb[2], (size_t) (n_conv - 1) * c.x->nb[0]);
        window = ggml_cont(c.ctx, ggml_transpose(c.ctx, window));
        ggml_tensor * mul = ggml_mul(c.ctx, ggml_reshape_3d(c.ctx, window, C / n_heads, n_heads, T), tap);
        c.residual = ggml_reshape_2d(c.ctx, mul, C, T);
        c.add = ggml_add(c.ctx, c.reshaped, c.residual);
        c.out = ggml_add(c.ctx, c.add, ggml_reshape_2d(c.ctx, window, C, T));
        c.gf  = ggml_new_graph(c.ctx);
        ggml_build_forward_expand(c.gf, c.out);
        c.i_conv = find_node(c.gf, c.conv);
        const ggml_cl_conv_add_plan p = ggml_cl_conv_add_match(c.gf, c.i_conv);
        {
            alloc_run a;
            const bool ready = a.alloc(c, { history, c.w });
            CHECK(ready && p.verdict == GGML_CL_CONV_ADD_FUSE && p.residual == c.residual && data_overlap(mul, c.x),
                  "T-A alias: the plan fuses and the allocator gives the lifted MUL the memory of the conv's source");
            if (ready && p.verdict == GGML_CL_CONV_ADD_FUSE) {
                const char * why = ggml_cl_conv_add_lift_refuse(c.gf, c.i_conv, p, data_overlap, nullptr);
                CHECK(why != nullptr && std::strcmp(why, "alias") == 0, "T-A alias: the lift rule refuses it, `alias`");
                const std::vector<uint8_t> ref = a.run(c, std::vector<ggml_tensor *>(c.gf->nodes, c.gf->nodes + c.gf->n_nodes));
                CHECK(ref != a.run(c, lifted_order(c.gf, c.i_conv, p)),
                      "T-A alias: the lifted order's bytes differ from the graph order's there (the refusal is needed)");
            }
        }
        ggml_free(c.ctx);
    }

    // `lift`: between the RESHAPE and the ADD a MUL and two VIEWs of it, the ADD reading the second: the combine's own
    // node sequence for two experts and one token
    {
        const int64_t C = 1024, n_conv = 4;
        chain c;
        c.ctx = new_ctx();
        build_leaves(c, C, 1, 1, n_conv);
        c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
        c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, 1);
        ggml_tensor * mul = ggml_mul(c.ctx, ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, C, 2, 1),
                                     ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 1, 2, 1));
        ggml_tensor * v0  = ggml_view_2d(c.ctx, mul, C, 1, mul->nb[2], 0);
        ggml_tensor * v1  = ggml_view_2d(c.ctx, mul, C, 1, mul->nb[2], mul->nb[1]);
        c.gf = ggml_new_graph(c.ctx);
        ggml_build_forward_expand(c.gf, c.reshaped);
        ggml_build_forward_expand(c.gf, v0);
        ggml_build_forward_expand(c.gf, v1);
        c.add = ggml_add(c.ctx, c.reshaped, v1);
        ggml_build_forward_expand(c.gf, ggml_scale(c.ctx, c.add, 0.5f));
        c.i_conv = find_node(c.gf, c.conv);
        const ggml_cl_conv_add_plan p = ggml_cl_conv_add_match(c.gf, c.i_conv);
        CHECK(p.verdict == GGML_CL_CONV_ADD_FUSE && p.i_add == c.i_conv + 5 && p.residual == v1,
              "T-A lift: the plan lifts the MUL and its two VIEWs");
        if (p.verdict == GGML_CL_CONV_ADD_FUSE) {
            g_combine_takes = true;
            g_combine_asked.clear();
            const char * why = ggml_cl_conv_add_lift_refuse(c.gf, c.i_conv, p, data_overlap, combine_takes);
            CHECK(why != nullptr && std::strcmp(why, "lift") == 0, "T-A lift: a MUL the MoE combine takes is refused, `lift`");
            CHECK(g_combine_asked.size() == 1 && g_combine_asked[0] == mul, "T-A lift: the combine is asked about the MUL only");
            g_combine_takes = false;
            CHECK(ggml_cl_conv_add_lift_refuse(c.gf, c.i_conv, p, data_overlap, combine_takes) == nullptr,
                  "T-A lift: a MUL the MoE combine does not take is lifted");
            CHECK(ggml_cl_conv_add_lift_refuse(c.gf, c.i_conv, p, data_overlap, nullptr) == nullptr,
                  "T-A lift: with the MoE combine off the MUL is lifted");
        }
        ggml_free(c.ctx);
    }
}

// the switch on raw texts: "1" is item C, null (unset) the tail (0288), and "", "0", "2", "on" and "11" are off
static void test_switch() {
    struct sw {
        const char * env;
        int want;
    };
    static const sw k_cases[] = {
        { nullptr, 2 }, { "", 0 }, { "0", 0 }, { "2", 0 }, { "on", 0 }, { "11", 0 }, { "1", 1 },
    };
    for (const sw & c : k_cases) {
        const int got = ggml_cl_conv_add_wanted(c.env);
        char what[256];
        std::snprintf(what, sizeof what, "the switch env=%s: expected %d, got %d",
                      c.env != nullptr ? c.env : "(unset)", c.want, got);
        CHECK(got == c.want, what);
    }
}

// T-S: the dispatch's text in ggml-opencl.cpp
static void test_source(const char * path) {
    std::ifstream f(path);
    std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    CHECK(src.find("#include \"ggml-opencl-conv-add.h\"") != std::string::npos,
          "T-S1: ggml-opencl.cpp includes ggml-opencl-conv-add.h");

    const size_t a = src.find("static bool ggml_opencl_can_fuse(");
    const size_t b = a == std::string::npos ? a : src.find("if (!ggml_can_fuse(cgraph, node_idx, ops))", a);
    const bool span = a != std::string::npos && b != std::string::npos && b > a;
    std::string seg;
    if (span) {
        seg = src.substr(a, b - a);
    }
    CHECK(span && seg.find("ggml_cl_conv_add_match(") != std::string::npos,
          "T-S2: the ggml_opencl_can_fuse span before the stock refusal calls ggml_cl_conv_add_match");
    CHECK(span && seg.find("ggml_cl_tensors_overlap(") != std::string::npos &&
          seg.find("ggml_cl_downgrade(\"op=SSM_CONV_ADD path=chain reason=%s\"") != std::string::npos,
          "T-S3: the same span checks an alias and carries the DOWNGRADE format string");

    {
        const size_t sa = src.find("ggml_opencl_op_rms_norm_fused(backend, node, cgraph->nodes[i+1]);");
        const size_t sb = src.find("// ssm_conv + silu, as llama.cpp CUDA fuses it");
        const size_t sc = src.find("ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD })");
        bool ok = sa != std::string::npos && sb != std::string::npos && sc != std::string::npos && sa < sc && sc < sb;
        if (ok) {
            const size_t from = sc > 200 ? sc - 200 : 0;
            ok = src.substr(from, sc - from).find("backend_ctx->fuse_conv_add") != std::string::npos;
        }
        CHECK(ok, "T-S4: the pass names {SSM_CONV, ADD} behind the rms_norm fusion, before the conv+silu "
                  "precedent, with backend_ctx->fuse_conv_add in the 200 characters before it");
    }

    {
        const std::string sub = "ggml_cl_conv_add_wanted(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FUSE_CONV_ADD))";
        int n = 0;
        for (size_t p = src.find(sub); p != std::string::npos; p = src.find(sub, p + sub.size())) {
            n++;
        }
        char what[320];
        std::snprintf(what, sizeof what,
                      "T-S5: the switch's reader hands ggml_cl_conv_add_wanted the helper's text (patch 0274's "
                      "rule): %d occurrences, expected one", n);
        CHECK(n == 1, what);
    }

    // 0442: the lifted nodes run before every fused launch of the pass, and the can_fuse branch checks them
    // against the conv's sources (the mutation: deleting the lift call fails T-S6)
    {
        const size_t sc = src.find("ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD })");
        const size_t sl = sc == std::string::npos ? sc : src.find("ggml_cl_conv_add_lift(backend, backend_ctx, cgraph, i, plan);", sc);
        const size_t sf = sc == std::string::npos ? sc : src.find("ggml_cl_ssm_conv_tail(", sc);
        CHECK(sl != std::string::npos && sf != std::string::npos && sl < sf,
              "T-S6: the conv-add pass runs ggml_cl_conv_add_lift before its first fused launch");
        CHECK(span && seg.find("ggml_cl_conv_add_lift_refuse(cgraph, node_idx, plan, ggml_cl_tensors_overlap,") !=
                          std::string::npos &&
              seg.find("backend_ctx->fuse_moe_combine ? ggml_opencl_moe_combine_takes : nullptr)") != std::string::npos,
              "T-S7: the can_fuse branch hands the lift rule its buffers' overlap and the MoE combine's match");
    }
}

int main() {
    test_shape_rule();
    test_match();
    test_lift();
    test_replay();
    test_alloc();
    test_switch();
#ifdef GGML_OPENCL_SRC_PATH
    test_source(GGML_OPENCL_SRC_PATH);
#else
    CHECK(false, "T-S: GGML_OPENCL_SRC_PATH is not defined (the CMake entry sets it to ggml-opencl.cpp)");
#endif

    if (g_bad != 0) {
        std::printf("%d of the conv-add rule's checks failed\n", g_bad);
        return 1;
    }
    std::printf("conv-add rule: all OK device-free\n");
    return 0;
}
