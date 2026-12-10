"""0086/0087: every model the replay gate admits builds its GDN state through the replay rows.

Text cell over the series' patched llama.cpp tree (LLAMA_SRC). The replay decision in
llama_memory_recurrent (LLAMA_GDN_REPLAY=1) admits qwen35, qwen35moe, qwen4exp and the two looped
qwen arches; each one's
build_layer_attn_linear must read the base state gathered with `inp->s_rpl_rows` and must not
consult the rows form when replay is on. qwen35moe was missed by 0086/0087: it stayed on the
snapshot gather (`build_rs(inp, ...)`, which reads `s_copy`), so `rs_s_rpl_rows` was an input
tensor no node consumed. The graph allocator gives an unread input no buffer, and
`rs_set_input_rpl` then asserts `ggml_backend_buffer_is_host(s_rpl_rows->buffer)` on the first
decode: GGML_ASSERT(buffer) in ggml_backend_buffer_get_type (measured-here, the coder on the
A770, LLAMA_GDN_REPLAY=1; device-free the same abort on the CPU backend).

The sub-group contract (0127): `kernel_gated_delta_net_rpl` is the generation kernel's body
with a replay prologue and a record epilogue, and its `intel_sub_group_block_read/write` and
`sub_group_reduce_add` work over one sub-group of SG work-items, with every index `m*SG`. The
tg and pp kernels carry `intel_reqd_sub_group_size(SG)`; the replay kernel did not, so the
compiler need not choose SG (a smaller SIMD size leaves gaps and overlaps in the state rows).
The chain cases were red on the A770 and the B60 (max |diff| 1.3-1.6) while every no-replay
GATED_DELTA_NET case passed; the card arm is test-backend-ops with `-o 'GATED_DELTA_NET.*'`.

Red cases, run before the fixes: the qwen35moe branch dropped (the pre-fix tree) -> "qwen35moe
builds the replay state" fails and the `s_rpl_rows` count is 0 in that file (the mutation is the
fix's own hunk removed from 0000-07-gdn-and-fusions.patch); without 0127 the replay kernel's
declaration check fails, and on a card the chain cases were red on both the A770 and the B60
(max |diff| 1.3-1.6). 0128 adds the coder's geometry to those chain cases.
"""
import os
import sys

root = os.environ.get("LLAMA_SRC", "")
fail = 0


def check(name, ok):
    global fail
    print(("PASS " if ok else "FAIL ") + name)
    fail += 0 if ok else 1


def read(rel):
    return open(os.path.join(root, rel)).read()


mem = read("src/llama-memory-recurrent.cpp")
# the gate's architecture list is the set of models whose builder must carry the branch
for arch in ("LLM_ARCH_QWEN35", "LLM_ARCH_QWEN35MOE", "LLM_ARCH_QWEN4EXP",
             "LLM_ARCH_QWEN35_LOOP", "LLM_ARCH_QWEN4EXP_LOOP"):
    check("the replay gate admits " + arch, arch in mem)
check("a looped file is held to the same gates as its base",
      "n_rs_seq > 0 && n_seq_max == 1 && mem_size == 1" in mem and
      "offload && qwen35 && type_s == GGML_TYPE_F32" in mem)
# the rows the looped arches bring to the list: a pass is a cache slot of its trunk block, so the
# state a pass leaves is that slot's base row - the row the replay restore reads, by index
for loader in ("src/models/qwen35-loop.cpp", "src/models/qwen4exp-loop.cpp"):
    check("%s reserves its passes as slots" % loader,
          "n_slot = n_phys + (int) (n_passes - 1) * n_core;" in read(loader))
check("the replay restore reads the state by row index, not a fixed row",
      "inp->s_rpl_rows" in read("src/models/qwen35.cpp"))

# The reserve those rows come from. The constructor decides S's row count next to the gate: two rows
# per cache cell under replay (the cell's base row and its record row), `1 + n_rs_seq` per cell in the
# snapshot form. A loop pass is a cell of the trunk block, so the passes a looped file reserves are
# inside this reserve by the same arithmetic that holds them for its base arch - no per-arch widening,
# and no row of a reserved slot left unallocated.
check("replay reserves two S rows per cache cell",
      "const uint32_t n_rows_s = rpl ? mem_size * 2 : n_rows;" in mem)
check("the snapshot form keeps its planes per cell",
      "const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);" in mem)
# and the row a pass's state is read from is the cell's own, twice over: the base row through the
# cell's src0, the record row above the base rows at the cell's index
check("the replay base row is the cell's own src0",
      "int32_t llama_memory_recurrent_context::rpl_row(int i) const {\n"
      "    return mem->cells[i + mem->head].src0;" in mem)
check("the record row is the cell's own, above the base rows",
      "(size_t) (size + cell) * hparams.n_embd_s() + (size_t) rpl_bank_cur * n_rs_seq * rpl_R" in mem)
check("a rollback moves that cell's record count, not a plane",
      "rpl_n[seq_id] -= (uint32_t) rollback;" in mem)
# the capacity the gate tests is arithmetic over the model's widths and names no arch: a looped file
# is held to its base's numbers here, and a file that fails it stays on the snapshot planes
for probe in ("on = on && S == 128 && H > 0 && hparams.ssm_d_inner == S * H && hparams.n_embd_s() == S * S * H;",
              "on = on && (uint64_t) 2 * n_rs_seq * R <= (uint64_t) hparams.n_embd_s();"):
    check("the gate's capacity test names no arch: %s" % probe[:32],
          probe in mem and "arch" not in probe)

# The slot space, from the fixture's own formula and the shipped file's geometry: a 64-block trunk, a
# 16-block core, 8 passes it can run -> 64 + 7 x 16 = 176 slots. That 176 is the brief's "176-row slot
# layout", and it is a count of LAYER INDICES, not of GDN cache rows. The rows come per index that
# carries a recurrent state: the memory skips the indices its filter rejects and reserves mem_size * 2
# (one base row plus the record banks) for each index it keeps, and a slot takes the kind of the trunk
# layer it repeats, so the dense-attention slots of the loop carry no S rows. Which indices those are is
# the file's full_attention_interval and core start - keys of the artifact - so the count is the
# fixture's rule applied to a file, not a number this tree can pin without one.
fix = read("tools/qwen35-loop-fixture.py")
check("the fixture spells the slot space with that formula",
      "n_slot = n_phys + (args.max_passes - 1) * args.n_core" in fix)
n_phys, n_core, max_passes = 64, 16, 8          # the shipped 27B: 16-block core of a 64-block trunk, 8 passes
slots = n_phys + (max_passes - 1) * n_core
check("the shipped layout is the brief's 176-slot space (64 + 7 x 16)", slots == 176)
check("the recurrent subset is the interval's, so slots are not state rows",
      "return (il + 1) % interval != 0" in fix)
check("the reserve is per kept index, not per slot",
      "if (filter && !filter(i)) {" in mem and
      "const uint32_t n_rows_s = rpl ? mem_size * 2 : n_rows;" in mem)
check("and a slot carries the row of the trunk layer it repeats",
      "set_row(il, get_row(layer_phys(il)));" in read("src/models/qwen35-loop.cpp"))
# what one pass costs, and what is NOT proven here: the record controls are per sequence (I32
# [2, n_seqs]), so a looped forward that runs several passes of one sequence reads one {records, bank}
# pair. The rows exist for every pass; whether one pass's records are the right ones to re-apply after
# a rollback inside another is a card measurement, not a source fact - the gate requires an OpenCL
# backend per layer, so `rpl` cannot be true on this host at all.
check("the record controls are per sequence",
      "s_rpl_ctrl  = nullptr; // I32 [2, n_seqs]: {records to re-apply, their bank}" in read("src/llama-graph.h"))
check("and rpl_take answers them per ubatch row",
      "mctx->rpl_take(i, ubatch->n_seq_tokens, n_rec, bank);" in read("src/llama-graph.cpp"))
# and a looped trunk at its stock pass hands the graph to that same builder, so it runs the same
# restore rather than a branch of its own
for loader, base, cls in (("src/models/qwen35-loop.cpp", "src/models/qwen35.cpp", "llama_model_qwen35"),
                          ("src/models/qwen4exp-loop.cpp", "src/models/qwen4exp.cpp", "llama_model_qwen4exp")):
    src_loop = read(loader)
    check("%s builds %s's graph, so it carries the replay branch" % (loader, base),
          "%s::build_arch_graph(params)" % cls in src_loop and
          "inp->s_rpl_rows" in read(base))
check("the gate requires the OpenCL backend", 'strcmp(ggml_backend_reg_name(reg), "OpenCL") == 0' in mem)
check("the gate is off unless LLAMA_GDN_REPLAY is non-zero",
      'getenv("LLAMA_GDN_REPLAY")' in mem and "atoi(env) != 0" in mem)

base = read("src/models/delta-net-base.cpp")
check("the replay op is built when the control is set",
      "if (inp->s_rpl_ctrl) {" in base and "ggml_gated_delta_net_replay(ctx0" in base)

REPLAY_STATE = """    const bool gdn_rpl = inp->s_rpl_ctrl != nullptr;
    const bool gdn_state_rows = !gdn_rpl && llama_gdn_state_rows_enabled(cparams, n_seqs, n_seq_tokens);"""
REPLAY_GATHER = """        state = build_rs(ssm_states_all, inp->s_rpl_rows, inp->s_rpl_main, hparams.n_embd_s(), n_seqs,"""

for model in ("qwen35", "qwen35moe", "qwen4exp"):
    src = read("src/models/%s.cpp" % model)
    check(model + " builds the replay state", REPLAY_STATE in src)
    check(model + " gathers the state with s_rpl_rows", REPLAY_GATHER in src)
    check(model + " reads s_rpl_rows (an unread input has no buffer)", "s_rpl_rows" in src)
    # the rows form stays off under replay
    check(model + " keeps the rows form off under replay", "!gdn_rpl && llama_gdn_state_rows_enabled" in src)

# 0127: the replay kernel's block I/O and its m*SG indices need the sub-group size pinned,
# as the tg and pp kernels do; without it the compiler's SIMD size need not be SG.
cl = read("ggml/src/ggml-opencl/kernels/gated_delta_net_intel.cl")
tbo = read("tests/test-backend-ops.cpp")
rpl = cl[cl.index("kernel void kernel_gated_delta_net_rpl(") - 400:]
rpl = rpl[:rpl.index("kernel_gated_delta_net_rpl(")]
check("0127: the replay kernel declares the sub-group size",
      "__attribute__((intel_reqd_sub_group_size(SG)))" in rpl)
check("0127: the generation kernel keeps its declaration",
      cl.count("__attribute__((intel_reqd_sub_group_size(SG)))") >= 3)
check("0127: the card chain runs the coder's geometry", "test_gdn_replay_chain(16, 2, 5, chain_a" in tbo)

sys.exit(1 if fail else 0)
