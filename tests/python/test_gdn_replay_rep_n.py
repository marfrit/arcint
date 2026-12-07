"""0354: under GDN record replay no graph input is left without a reader (rs_rep_n).

Text cell over the series' patched llama.cpp tree (LLAMA_SRC). Upstream's delta-net replay
(rs_replay, on for qwen35/qwen35moe/qwen4exp whenever n_rs_seq > 0, i.e. with MTP) adds the
inputs rs_rep_cols and rs_rep_n in build_rs_inp_impl. rs_rep_cols is read by the conv window in
every mode; rs_rep_n is read only by ggml_gated_delta_net_ext in build_recurrent_attn_replay.
With LLAMA_GDN_REPLAY on, build_recurrent_attn builds the record-replay op and returns before
that dispatch, so rs_rep_n had no reader. The graph allocator gives an unread input no buffer,
and set_input_rep's ggml_backend_buffer_is_host(rep_n->buffer) aborted the first decode:
GGML_ASSERT(buffer) in ggml_backend_buffer_get_type (measured-here: Qwen3.8-27B with MTP and
LLAMA_GDN_REPLAY=1 on the B70, the first chat request). The record-replay gate needs every
recurrent layer on the OpenCL backend, so no CPU process engages it: the behaviour is shown
on a card, this cell holds the structure.

Red case, run before the fix: the tree without 0354 -> "rs_rep_n is created only without
record replay" and "set_input_rep accepts an absent rs_rep_n" fail.
"""
import os
import re
import sys

root = os.environ.get("LLAMA_SRC", "")
fail = 0


def check(name, ok):
    global fail
    print(("PASS " if ok else "FAIL ") + name)
    fail += 0 if ok else 1


def read(rel):
    return open(os.path.join(root, rel)).read()


def body(src, head):
    """The brace-balanced body of the first function whose definition starts with `head`."""
    i = src.index(head)
    i = src.index("{", i)
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j + 1]
    raise ValueError(head)


graph = read("src/llama-graph.cpp")
base = read("src/models/delta-net-base.cpp")

# who reads rep_n: only the ext op of build_recurrent_attn_replay, in every model source
readers = []
for rel in ["src/models/" + f for f in sorted(os.listdir(os.path.join(root, "src/models"))) if f.endswith(".cpp")]:
    for m in re.finditer(r"inp->rep_n\b", read(rel)):
        readers.append(rel)
check("rs_rep_n has exactly one reader in the models (delta-net-base.cpp)", readers == ["src/models/delta-net-base.cpp"])
replay = body(base, "ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(")
check("that reader is build_recurrent_attn_replay's ggml_gated_delta_net_ext", "inp->rep_n" in replay
      and "ggml_gated_delta_net_ext(" in replay)

# under record replay build_recurrent_attn returns before the rs_replay dispatch
attn = body(base, "ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(")
i_rpl = attn.find("if (inp->s_rpl_ctrl) {")
i_dsp = attn.find("if (cparams.rs_replay) {")
check("build_recurrent_attn takes the record replay before the rs_replay dispatch", 0 <= i_rpl < i_dsp)
rpl_block = body(attn[i_rpl:], "if (inp->s_rpl_ctrl)")
check("the record-replay block returns (rs_rep_n is not reached)", "return output;" in rpl_block
      and "inp->rep_n" not in rpl_block)

# so the input exists only without record replay, and set_input_rep accepts its absence
impl = body(graph, "static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(")
m = re.search(r"if \(!mctx_cur->get_rpl\(\)\) \{", impl)
created = impl.find("inp->rep_n = ggml_new_tensor_1d(")
check("rs_rep_n is created only without record replay",
      m is not None and created > m.start() and created < m.start() + len(body(impl[m.start():], "if (!mctx_cur->get_rpl())")))
check("rs_rep_cols is still created under record replay (the conv window reads it)",
      "inp->rep_cols = ggml_new_tensor_2d(" in impl and "if (!mctx_cur->get_rpl()) {\n            inp->rep_cols" not in impl)
rep = body(graph, "void llm_graph_input_rs::set_input_rep(")
check("set_input_rep accepts an absent rs_rep_n",
      re.search(r"if \(rep_n\) \{\s*GGML_ASSERT\(ggml_backend_buffer_is_host\(rep_n->buffer\)\);", rep) is not None
      and "rep_n ? (int32_t *) rep_n->data : nullptr" in rep and "if (reps) {" in rep)

sys.exit(1 if fail else 0)
