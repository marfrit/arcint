#!/usr/bin/env python3
"""Synthetic GGUF fixture for the looped Flash-Next port (arcint, qwen4exp_loop).

Writes two files that share their weights:

  <out>.base.gguf   the dense qwen4exp reference of tools/qwen4-dense-fixture.py, with one MTP
                    block (general.architecture = qwen4exp, block_count = n_base + 1)
  <out>.gguf        the same trunk as qwen4exp_loop: the n_base prelude blocks, the core
                    [n_base, n_base + n_core) written ONCE, the coda blocks and the unadapted tail
                    behind them, the MTP block moved behind them, and the loop schema on top

The base part of the loop file is copied out of the base file tensor by tensor, so a layer that
exists in both holds the same bytes: the T=1 stock-identity test then compares the two files and
any difference is a port bug, never a fixture artifact. All weights are synthetic pseudo-random
values drawn from the tensor name - no model data, no trained adapter, nothing from a checkpoint.

Schema (v3, the layout the reference adapter checkpoint ships; see
the loop campaign's decision record):

    loop.workspace_entry.{entry_a,entry_b,g_state_base,g_state_pass,g_state_rem,
                          g_mix_base,g_mix_pass,g_mix_rem,norm_a.weight,norm_s.weight}
    blk.<core_start+i>.loop_mixer.{norm.weight,mix_a,mix_b,gamma,delta_kappa,
                                   gamma_pass,gamma_rem,dkappa_pass,dkappa_rem}
    blk.<g>.loop_lora.<site>.{lora_a,lora_b,pass_delta,rem_delta}   (coda: only lora_a, lora_b)

Leaf names and shapes are the adapter checkpoint's own (fn_ckpt_final_header.json, 863 tensors),
under the GGUF-side prefixes above: H = hc_count*n_embd is the flat hyper-connection width, the
entry and mixer projections run at loop.entry_rank and loop.mixer_rank (128 and 128 as shipped),
the LoRA sites at loop.lora_rank (16), and every
pass- or remainder-varying gate is ONE tensor of max_passes - 1 rows, not one tensor a pass.
Written in HF (out, in) order, which is how the loader sees them reversed as {in, out}.
The three norm weights are 1.0-centred in the file, like the checkpoint's.

Mutators for the loader's refusal paths: --mutate bad-count, bad-start, bad-coda, bad-rank,
bad-alpha, bad-hc-count, bad-gates, bad-entry, skip-loop-keys, overlap-mtp, dflash, and for the
rank keys: legacy-ranks (only loop.gate_rank, the generation before the split), no-ranks (neither
entry_rank, mixer_rank nor gate_rank), bad-entry-rank and bad-mixer-rank (a declared width that
disagrees with the tensors). --entry-rank / --mixer-rank differ for the v4 recipe's case.

    python3 tools/qwen4-loop-fixture.py --out /tmp/loop            # default dims
    python3 tools/qwen4-loop-fixture.py --out /tmp/loop --mutate bad-count
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(REPO / "gguf-py"))
import gguf  # noqa: E402

DENSE = Path(__file__).resolve().parent / "qwen4-dense-fixture.py"

# the reference schema's projection families. A block carries the attention family of its own type
# and the MLP family its MLP asks for, exactly as the reference checkpoint does - the loader reads
# the same families and refuses a core or coda block that is missing one.
SUBPATHS_LINEAR_ATTN = (
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
    "linear_attn.in_proj_a", "linear_attn.out_proj",
)
SUBPATHS_SELF_ATTN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
SUBPATHS_MLP_DENSE = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SUBPATHS_MLP_MOE = (  # the checkpoint's MoE sites: no shared_expert_gate, no per-expert tensor
    "mlp.gate",
    "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
)


def subpaths_of(kind: str, mlp_only: bool) -> tuple:
    attn = SUBPATHS_SELF_ATTN if dense_is_full_attention(kind) else SUBPATHS_LINEAR_ATTN
    return attn + (SUBPATHS_MLP_DENSE if mlp_only else SUBPATHS_MLP_MOE)


def load_dense():
    spec = importlib.util.spec_from_file_location("qwen4_dense_fixture", DENSE)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(1, str(DENSE.parent))
    spec.loader.exec_module(mod)
    return mod


def pseudo(name: str, shape) -> np.ndarray:
    """Deterministic values from the tensor name alone: the same name and shape give the same
    bytes in either file, which is what makes the base file a valid reference for T=1."""
    n = int(np.prod(shape)) if len(shape) else 1
    out = np.empty(n, dtype=np.float32)
    h = hashlib.sha256(f"{name}|{tuple(shape)}".encode()).digest()
    i = 0
    k = 0
    while i < n:
        blk = hashlib.sha256(h + np.uint32(k).tobytes()).digest()
        for j in range(0, len(blk), 4):
            if i >= n:
                break
            u = int.from_bytes(blk[j:j + 4], sys.byteorder)
            out[i] = (u % (1 << 24)) / float(1 << 23) - 1.0
            i += 1
        k += 1
    out = out.reshape(tuple(shape) if len(shape) else (1,))
    if name.endswith("norm.weight") or name.endswith("norm_a.weight") or name.endswith("norm_s.weight"):
        return 1.0 + 0.05 * out  # the file's 1.0-centring of the RMSNorm weights
    return 0.02 * out


def sub_dims(CFG):
    """(out, in) of every projection of the reference schema, at the fixture's dims."""
    H = CFG["hidden_size"]
    hd = CFG["head_dim"]
    nh, nkv = CFG["num_attention_heads"], CFG["num_key_value_heads"]
    kd, vh, vhd = CFG["linear_key_head_dim"], CFG["linear_num_value_heads"], CFG["linear_value_head_dim"]
    nk = CFG["linear_num_key_heads"]
    ff, ff_exp, n_exp = CFG["intermediate_size"], CFG["shared_expert_intermediate_size"], CFG["num_experts"]
    return {
        "linear_attn.in_proj_qkv": (2 * nk * kd + vh * vhd, H),
        "linear_attn.in_proj_z":   (vh * vhd, H),
        "linear_attn.in_proj_b":   (vh, H),
        "linear_attn.in_proj_a":   (vh, H),
        "linear_attn.out_proj":    (H, vh * vhd),
        # the fused [q | gate] projection, which is what the engine's attn_q is (qwen4exp.cpp:
        # create_tensor_qkv with n_embd_head_k*n_head*2) and what the artifact's adapter names
        # (fn_ckpt_final_header.json: self_attn.q_proj.lora_b [12288, 16], "gated Q + gate").
        "self_attn.q_proj":        (2 * nh * hd, H),
        "self_attn.k_proj":        (nkv * hd, H),
        "self_attn.v_proj":        (nkv * hd, H),
        "self_attn.o_proj":        (H, nh * hd),
        "mlp.gate_proj":           (ff, H),
        "mlp.up_proj":             (ff, H),
        "mlp.down_proj":           (H, ff),
        "mlp.gate":                (n_exp, H),
        "mlp.shared_expert_gate":  (1, H),
        "mlp.shared_expert.gate_proj": (ff_exp, H),
        "mlp.shared_expert.up_proj":   (ff_exp, H),
        "mlp.shared_expert.down_proj": (H, ff_exp),
    }


# the fixture's trunk schedule: 3 prelude, 3 core, 2 coda, both attention families in the core
# and in the coda. Layer 4 is full attention without an indexer, so a dense-attention block.
TRUNK_KINDS = ["linear_attention", "linear_attention", "full_attention",
               "linear_attention", "full_attention", "linear_attention",
               "full_attention", "linear_attention",
               # the two blocks a --n-tail fixture adds behind the coda: one of each kind, so the
               # unadapted walk covers both subpath families. Slicing at n_trunk keeps every file
               # written without --n-tail exactly as before.
               "full_attention", "linear_attention"]
TRUNK_QSA = [2, 6]


def shrink(dense, args):
    """The dense fixture's schema at the loop fixture's trunk and a few MB of MLP widths."""
    global dense_is_full_attention
    dense_is_full_attention = dense.is_full_attention

    n_trunk = args.n_base + args.n_core + args.n_coda + args.n_tail
    if n_trunk > len(TRUNK_KINDS):
        raise SystemExit(f"the trunk schedule covers at most {len(TRUNK_KINDS)} blocks")
    kinds = TRUNK_KINDS[:n_trunk]
    dense.CFG["num_hidden_layers"] = n_trunk
    dense.CFG["layer_types"] = kinds
    dense.CFG["qsa_layers"] = [il for il in TRUNK_QSA if il < n_trunk and dense.is_full_attention(kinds[il])]
    dense.CFG["dense_attention_layers"] = [
        il for il, k in enumerate(kinds) if dense.is_full_attention(k) and il not in dense.CFG["qsa_layers"]]

    if args.tiny:
        for k in ("intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size"):
            dense.CFG[k] = 384
        dense.CFG["num_experts"] = 8
        dense.CFG["num_experts_per_tok"] = 1


def write_gguf_meta(w, dense, args, arch, block_count, no_qsa=False, mtp=True):
    """The dense fixture's metadata block, with the architecture and the block count given."""
    CFG = dense.CFG
    w.add_name(f"qwen4-loop-fixture-{arch}")
    w.add_file_type(int(gguf.LlamaFileType.ALL_F32))
    w.add_context_length(CFG["max_position_embeddings"])
    w.add_embedding_length(CFG["hidden_size"])
    w.add_block_count(block_count)
    w.add_feed_forward_length(CFG["intermediate_size"])
    w.add_head_count(CFG["num_attention_heads"])
    w.add_head_count_kv(CFG["num_key_value_heads"])
    w.add_key_length(CFG["head_dim"])
    w.add_value_length(CFG["head_dim"])
    w.add_rope_dimension_count(int(CFG["head_dim"] * CFG["partial_rotary_factor"]))
    w.add_rope_dimension_sections(CFG["mrope_section"])
    w.add_rope_freq_base(CFG["rope_theta"])
    w.add_layer_norm_rms_eps(CFG["rms_norm_eps"])
    layer_types = CFG["layer_types"] + (["full_attention"] if mtp else [])
    w.add_recurrent_layers([t == "linear_attention" for t in layer_types])
    w.add_full_attention_interval(2)
    if not no_qsa:
        w.add_attention_compress_ratios(
            [CFG["indexer_compress_ratio"] if dense.is_full_attention(t) else 0 for t in layer_types])
        w.add_indexer_head_count(CFG["indexer_n_heads"])
        w.add_indexer_key_length(CFG["indexer_head_dim"])
        w.add_indexer_top_k(CFG["indexer_budget"])
    w.add_hyper_connection_count(CFG["hc_count"])
    w.add_hyper_connection_low_rank(CFG["hc_lowrank"])
    w.add_ssm_conv_kernel(CFG["linear_conv_kernel_dim"])
    w.add_ssm_state_size(CFG["linear_key_head_dim"])
    w.add_ssm_inner_size(CFG["linear_value_head_dim"] * CFG["linear_num_value_heads"])
    w.add_ssm_time_step_rank(CFG["linear_num_value_heads"])
    w.add_ssm_group_count(CFG["linear_num_key_heads"])
    w.add_expert_count(CFG["num_experts"])
    w.add_expert_used_count(CFG["num_experts_per_tok"])
    w.add_expert_feed_forward_length(CFG["moe_intermediate_size"])
    w.add_expert_shared_feed_forward_length(CFG["shared_expert_intermediate_size"])
    w.add_mlp_only_layers([True] * block_count)
    w.add_moe_every_n_layers(1)
    if mtp:
        w.add_nextn_predict_layers(1)
    dense.add_vocab(w)


def write_loop(out: Path, args, dense) -> dict:
    shrink(dense, args)
    CFG = dense.CFG
    H, hc = CFG["hidden_size"], CFG["hc_count"]
    P = hc * H
    mtp = args.mtp
    base = out.with_suffix(".base.gguf")
    hf = dense.hf_tensors(args.seed, False, mtp)
    tensors = dense.convert_like(hf)
    dense.write_gguf(base, tensors, False, mtp)

    core_start, core_end = args.core_start, args.core_start + args.n_core
    coda_start = core_end
    # The reference's own trunk shape (class: code). loop.coda_lora_layers counts the ADAPTED blocks
    # behind the core - coda_end = min(n_layers, core_end + coda_lora_layers), model.py:309, wrapped at
    # :311 - and the coda loop then runs the whole tail, `for lid in range(core_end, n_layers)` at :804,
    # unadapted beyond coda_end. So a file may carry more blocks behind the core than it adapts:
    # n_phys = core_end + n_coda + n_tail, with loop.coda_lora_layers = n_coda. The shipped Flash-Next
    # artifact is that shape (48 blocks, core 16..32, coda_lora_layers 8, blocks 40..47 unadapted).
    n_phys = core_end + args.n_coda + args.n_tail   # blocks in the file, without the MTP block
    tail_start = core_end + args.n_coda             # first block behind the core with no adapter
    if args.perturb_tail != 1.0 and args.n_tail == 0:
        raise SystemExit("--perturb-tail needs a tail: --n-tail > 0")

    # The invariant this fixture family rests on: the loop graph runs a coda block as the
    # first and only run of that layer, so its PLE state is the one the stock graph would use. No file
    # written here has a PLE layer behind the core (the dense fixture's trunk carries none at all, and
    # the shipped Flash-Next artifact keeps its single PLE layer at layer 1, inside the prelude), which
    # is why the ple arm of the coda cannot be made red with a fixture: it is inert by presence. If a
    # future trunk ever moves PLE behind the core, this assert is the place that has to say so and the
    # T=1/T>1 comparison becomes a real test.
    _ple = [il for il in dense.CFG.get("ple_layer_ids", []) if coda_start <= il < n_phys]
    assert not _ple, f"the fixture would put PLE in the coda range: {(_ple)}"

    w = gguf.GGUFWriter(out, "qwen4exp_loop")
    # block_count counts the MTP block as the dense fixture does; n_layer() is the trunk alone. With
    # --no-mtp the file is n_phys blocks and nothing else, as the shipped Flash-Next GGUF is.
    write_gguf_meta(w, dense, args, "qwen4exp_loop", n_phys + (1 if mtp else 0), mtp=mtp)

    # the trunk the base file holds and the physical blocks of the loop file are the same blocks;
    # the MTP block moves out of the way when the coda needs room behind the core
    n_trunk = CFG["num_hidden_layers"]
    assert n_phys == n_trunk, "the loop fixture's trunk is prelude + core + coda + tail"
    moved = 0
    for name, x in tensors.items():
        if name.startswith(f"blk.{n_trunk}.") and n_phys != n_trunk:
            name = f"blk.{n_phys}." + name[len(f"blk.{n_trunk}."):]
            moved += 1
        x = np.asarray(x, dtype=np.float32)
        if args.perturb_tail != 1.0 and name == f"blk.{tail_start}.ffn_down.weight":
            # the tail probe: ONE weight of the first unadapted block, scaled so that the block's own
            # MLP output moves by order one. If the looped graph does not run that block, this file's
            # answer is bit-identical to the same file unperturbed - which is what makes the probe a
            # test of the walk rather than of the weights. A flag, not a mutator, so it composes with
            # --mutate full-adapter.
            x = x * np.float32(args.perturb_tail)
        w.add_tensor(name, x, raw_dtype=gguf.GGMLQuantizationType.F32)

    loop_keys = {
        "loop.start":           (core_start,                     gguf.GGUFValueType.UINT32),
        "loop.end":             (core_end,                       gguf.GGUFValueType.UINT32),
        "loop.count":           (args.count,                     gguf.GGUFValueType.UINT32),
        "loop.max_passes":      (args.max_passes,                gguf.GGUFValueType.UINT32),
        "loop.entry_rank":      (args.entry_rank,                gguf.GGUFValueType.UINT32),
        "loop.mixer_rank":      (args.mixer_rank,                gguf.GGUFValueType.UINT32),
        "loop.lora_rank":       (args.lora_rank,                 gguf.GGUFValueType.UINT32),
        "loop.lora_alpha":      (args.lora_alpha,                gguf.GGUFValueType.FLOAT32),
        "loop.coda_lora_layers": (args.n_coda,                   gguf.GGUFValueType.UINT32),
        "loop.hc_count":        (args.hc_count,                  gguf.GGUFValueType.UINT32),
        "loop.cd_omega":        (args.cd_omega,                  gguf.GGUFValueType.FLOAT32),
        "loop.cd_ref":          (args.cd_ref,                    gguf.GGUFValueType.STRING),
        # The two mode rails of apply_loop_cd_hidden, under the doubled name the converter gives them:
        # tools/loop_adapter_gguf.py MODE_KEYS writes loop.loop_cd_rms_mode (str) and
        # loop.loop_cd_rms_match (bool), and writes them only under --with-mode-keys. --skip-mode-keys
        # below is that flag off, which is the shape of every file written before LoopCD.
        "loop.loop_cd_rms_mode":  (args.cd_rms_mode,             gguf.GGUFValueType.STRING),
        "loop.loop_cd_rms_match": (args.cd_rms_match,            gguf.GGUFValueType.BOOL),
    }

    if args.mutate == "legacy-ranks":
        # what loop_adapter_gguf.py did not always do: the file names only loop.gate_rank, whose 0137
        # meaning is the rank of the loop's gate projections, and the loader reads it as the fallback
        # width of entry and mixer. The adapter's LoRA leaves still come from loop.lora_rank.
        del loop_keys["loop.entry_rank"]
        del loop_keys["loop.mixer_rank"]
        loop_keys["loop.gate_rank"] = (args.gate_rank, gguf.GGUFValueType.UINT32)
    if args.mutate == "no-ranks":
        del loop_keys["loop.entry_rank"]
        del loop_keys["loop.mixer_rank"]
    # LoopCD: the same file with the mode keys taken back out, and with cd_ref out. Those ask the engine
    # what it defaults to, which is the only thing about a key that cannot be read from the file.
    if args.skip_mode_keys:
        for k in ("loop.loop_cd_rms_mode", "loop.loop_cd_rms_match"):
            del loop_keys[k]
    if args.skip_cd_ref:
        del loop_keys["loop.cd_ref"]

    n_t = 0

    def T(name, shape):
        nonlocal n_t
        a = pseudo(name, shape)
        leaf = name.rsplit(".", 1)[-1]
        gate = leaf in ("g_state_base", "g_mix_base", "g_state_pass", "g_state_rem",
                        "g_mix_pass", "g_mix_rem", "gamma", "delta_kappa", "gamma_pass",
                        "gamma_rem", "dkappa_pass", "dkappa_rem", "pass_delta", "rem_delta")
        if args.mutate in ("linear-attn-lora-dead", "self-attn-lora-dead"):
            # The plain file with one attention family's lora_b zeroed, nothing else touched: a zero B
            # is no LoRA, so that family's delta is exactly zero and every other site keeps its
            # values. A graph that applies the family answers differently from the plain file; a
            # graph that looks the family's sites up under a name the file does not carry skips them
            # and answers bit-identically, which is the failure these two files exist to expose.
            dead = "linear_attn" if args.mutate == "linear-attn-lora-dead" else "self_attn"
            if leaf == "lora_b" and f".{dead}." in name:
                a = np.zeros_like(a)
        elif args.mutate == "zero-adapter" and (gate or leaf == "lora_b"):
            # the identity probe: every gate vector exactly zero and every LoRA B exactly zero, which
            # is the reference's own short-circuit condition (a zero B is no LoRA; tanh(0)*term and
            # 0*delta vanish). lora_a, mix_a/b and entry_a/b stay non-zero on purpose, so the loader
            # still reads the shapes and the graph still runs the multiplications: the proof is
            # arithmetic, not a path that was skipped.
            a = np.zeros_like(a)
        elif args.mutate == "full-adapter" and (gate or "norm" in leaf):
            # the opposite: gates and norms at full amplitude, so the entry, both mixer families and
            # the LoRA all do real work and a dead site cannot hide behind a zero gate elsewhere
            a = (0.4 * a / max(float(np.abs(a).max()), 1e-6)).astype(np.float32)
        elif args.mutate == "qproj-half-width" and name.endswith(".self_attn.q_proj.lora_b"):
            # torch [out, rank], so the projection's own width is axis 0: cut it in half and leave
            # the rank intact. That makes this an orientation question and not a rank question - a
            # LoRA whose output width is neither the engine tensor's width nor something the file
            # says where to apply - and it is the width the artifact header carries.
            a = np.ascontiguousarray(a[: a.shape[0] // 2, :])
        w.add_tensor(name, a, raw_dtype=gguf.GGMLQuantizationType.F32)
        n_t += 1

    if args.mutate != "skip-loop-keys":
        for k, (v, vt) in loop_keys.items():
            if args.mutate == "bad-count" and k == "loop.count":
                v = 0
            if args.mutate == "bad-start" and k in ("loop.start", "loop.end"):
                v = v + args.n_base if k == "loop.start" else v
            if args.mutate == "bad-coda" and k == "loop.coda_lora_layers":
                v = args.n_coda + args.n_core
            if args.mutate == "short-coda" and k == "loop.coda_lora_layers":
                # The shape the shipped artifact has: FEWER adapted blocks than the
                # range behind the core holds. The reference adapts [core_end, core_end + coda_lora)
                # and runs [core_end, n_layers) (model.py:309-311, :804), so this file must load and its
                # tail must run unadapted - it is not an error and it is not a short trunk.
                v = args.n_coda - 1
            if args.mutate == "bad-rank" and k == "loop.lora_rank":
                v = 0
            if args.mutate == "bad-entry-rank" and k == "loop.entry_rank":
                v = v // 2   # the entry tensors stay at the width the file was built with
            if args.mutate == "bad-mixer-rank" and k == "loop.mixer_rank":
                v = v // 2
            if args.mutate == "bad-alpha" and k == "loop.lora_alpha":
                v = -1.0
            if args.mutate == "bad-gates" and k == "loop.max_passes":
                v = v + 1  # the file's gates hold max_passes - 1 rows, one fewer than this claims
            if args.mutate == "bad-hc-count" and k == "loop.hc_count":
                v = args.hc_count + 1
            if args.mutate == "overlap-mtp" and k == "loop.coda_lora_layers":
                v = args.n_coda + 1
            if args.mutate == "cd-prev":
                if k == "loop.cd_ref":
                    v = "prev"
                if k == "loop.cd_omega":
                    v = 0.15
            if args.mutate == "bad-cd" and k == "loop.cd_omega":
                v = 1.5
            if args.mutate == "bad-cd-ref" and k == "loop.cd_ref":
                v = "previous"
            if args.mutate == "count-above-reserve" and k == "loop.count":
                v = args.max_passes + 1
            w.add_key_value("qwen4exp_loop." + k, v, vt)

    if args.mutate != "skip-loop-tensors":
        G = args.max_passes - 1 - (1 if args.mutate == "bad-gates" else 0)  # the gate rows
        R, er, mr = args.lora_rank, args.entry_rank, args.mixer_rank

        # GGUF orientation, spelled out because it is easy to get backwards twice: T takes the TORCH
        # shape [out, in] and gguf-py writes a tensor's dims reversed, so the file ends up with
        # ne = [in, out] - what ggml_mul_mat wants as its first operand, the engine's convention,
        # and what convert_hf_to_gguf2.py produces for the real artifact (it hands the torch tensor
        # straight to add_tensor). The loader checks these as unordered pairs: it runs no loop math
        # and cannot pin an orientation the graph package has not chosen yet.
        def T_gguf(name, torch_shape):
            T(name, torch_shape)

        # the workspace entry, one instance for every core pass (SPEC 1.1)
        E = "loop.workspace_entry."
        T_gguf(E + "entry_a",      (er, 2 * P))
        T_gguf(E + "entry_b",      (P, er) if args.mutate != "bad-entry" else (er, 2 * P))
        for g in ("g_state", "g_mix"):
            T(f"{E}{g}_base", (P,))
            T_gguf(f"{E}{g}_pass", (G, P))
            T_gguf(f"{E}{g}_rem",  (G, P))
        T(E + "norm_a.weight", (P,))
        T(E + "norm_s.weight", (P,))

        # one cross-pass mixer per core layer (SPEC 1.2), shared by all passes
        for i in range(args.n_core):
            m = f"blk.{core_start + i}.loop_mixer."
            T(m + "norm.weight", (P,))
            T_gguf(m + "mix_a",       (mr, P))
            T_gguf(m + "mix_b",       (P, mr))
            T(m + "gamma",       (P,))
            T(m + "delta_kappa", (P,))
            T_gguf(m + "gamma_pass",  (G, P))
            T_gguf(m + "gamma_rem",   (G, P))
            T_gguf(m + "dkappa_pass", (G, P))
            T_gguf(m + "dkappa_rem",  (G, P))

        # the per-pass LoRA (SPEC 1.3): a core step carries the pass and remainder gates of every
        # site, a coda step runs once and carries neither
        dims = sub_dims(CFG)
        for g in list(range(core_start, core_end)) + list(range(coda_start, coda_start + args.n_coda)):
            gates = g < core_end
            for sp in subpaths_of(CFG["layer_types"][g], True):
                o, inp = dims[sp]
                pfx = f"blk.{g}.loop_lora.{sp}."
                T_gguf(pfx + "lora_a", (R, inp))
                T_gguf(pfx + "lora_b", (o, R))
                if gates:
                    T_gguf(pfx + "pass_delta", (G, R))
                    T_gguf(pfx + "rem_delta",  (G, R))

    if args.mutate == "dflash":
        # the checkpoint's own name, kept verbatim: three taps this build does not use
        for lid in (25, 35, 45):
            T(f"dflash_bridges.layer_{lid}.norm.weight", (P,))
            T(f"dflash_bridges.layer_{lid}.proj_a", (64, P))
            T(f"dflash_bridges.layer_{lid}.proj_b", (P, 64))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return dict(base=str(base), loop=str(out), n_base_tensors=len(tensors), n_loop_tensors=n_t,
                moved_mtp=moved, n_phys=n_phys, n_tensors_total=len(tensors) + n_t)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="loop gguf to write (the .base.gguf sits beside it)")
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--tiny", action=argparse.BooleanOptionalAction, default=True,
                    help="small MLP widths (default); --no-tiny uses the dense fixture's")
    ap.add_argument("--n-base", type=int, default=3, help="prelude blocks, the dense fixture's trunk")
    ap.add_argument("--n-core", type=int, default=3, help="core blocks, written once [n_base, n_base+n_core)")
    ap.add_argument("--n-coda", type=int, default=2,
                    help="coda blocks behind the core, i.e. loop.coda_lora_layers (the adapted ones)")
    ap.add_argument("--n-tail", type=int, default=0,
                    help="blocks behind the coda with NO adapter, as the artifact has 40..47 "
                         "(loop.coda_lora_layers stays --n-coda; the trunk runs to n_phys-1)")
    ap.add_argument("--perturb-tail", type=float, default=1.0,
                    help="scale blk.<core_end + n_coda>.ffn_down.weight of the LOOP file only, so a "
                         "test can see whether the unadapted tail ran (1.0 = leave it alone)")
    ap.add_argument("--count", type=int, default=2, help="loop.count, the default passes")
    ap.add_argument("--max-passes", type=int, default=8, help="loop.max_passes, the reserve")
    ap.add_argument("--entry-rank", type=int, default=128, help="loop.entry_rank, entry_a's short side")
    ap.add_argument("--mixer-rank", type=int, default=128, help="loop.mixer_rank, mix_a's short side")
    ap.add_argument("--gate-rank", type=int, default=128,
                    help="loop.gate_rank, the gate projections' rank (0137); only the legacy-ranks "
                         "mutator writes it, where it also stands for the entry and mixer width")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0, help="scale = alpha/rank")
    ap.add_argument("--hc-count", type=int, default=4, help="loop.hc_count, must equal the arch's hc count")
    ap.add_argument("--cd-omega", type=float, default=0.0)
    ap.add_argument("--cd-ref", default="first")
    ap.add_argument("--cd-rms-mode", default="global", choices=["global", "per_stream"],
                    help="loop.loop_cd_rms_mode: the extent the rms match runs over "
                         "(apply_loop_cd_hidden, loop_math.py:526-534). global is what the reference's "
                         "own call does - it leaves [.., hc*hidden] flat; per_stream reshapes to "
                         "[.., hc, hidden] and matches each stream on its own.")
    ap.add_argument("--cd-rms-match", action=argparse.BooleanOptionalAction, default=True,
                    help="loop.loop_cd_rms_match: renormalise the extrapolation to the last pass's rms "
                         "after the mix (loop_math.py:535-536)")
    ap.add_argument("--skip-mode-keys", action="store_true",
                    help="write neither mode key: the converter without --with-mode-keys")
    ap.add_argument("--skip-cd-ref", action="store_true", help="write no loop.cd_ref")
    ap.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True,
                    help="write the MTP block behind the coda (default); --no-mtp is the shipped "
                         "Flash-Next GGUF: n_phys blocks, no nextn_predict_layers key")
    ap.add_argument("--mutate", default="none",
                    choices=["none", "skip-loop-keys", "skip-loop-tensors", "bad-count", "bad-start",
                             "bad-coda", "short-coda", "bad-rank", "bad-alpha", "bad-hc-count", "bad-gates",
                             "bad-entry", "overlap-mtp", "dflash", "cd-prev", "bad-cd", "bad-cd-ref",
                             "legacy-ranks", "no-ranks", "bad-entry-rank", "bad-mixer-rank",
                             "zero-adapter", "full-adapter", "qproj-half-width",
                             "linear-attn-lora-dead", "self-attn-lora-dead"])
    args = ap.parse_args()
    if args.n_base + args.n_core != 6:
        sys.exit("the dense fixture's trunk is 6 blocks: keep n_base + n_core == 6")
    args.core_start = args.n_base

    out = args.out if args.out.suffix == ".gguf" else Path(str(args.out) + ".gguf")
    info = write_loop(out, args, load_dense())
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
