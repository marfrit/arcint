#!/usr/bin/env python3
"""qwen35-loop-fixture.py — synthetic `qwen35_loop` GGUFs for the 27B-core package.

Why a sibling of tools/qwen4-loop-fixture.py and not an extension of it: the 27B model is looped on a
DENSE `qwen35` base, which changes the schema in ways the Flash-Next writer cannot express.

  * no HyperConnection: one stream, so the entry/mixer vectors and the gates are `[n_embd]` and
    `[n_embd, gate_slots]` (GGUF order), not `[hc*n_embd, …]` with hc = 4;
  * tensor names are the flat ones of SPEC-looped-27b.md §8.1 (`loop_entry_a`, `blk.24.loop_mix_a`,
    `blk.24.lora_qkv_a`, …), not `loop.workspace_entry.entry_a` / `blk.N.loop_lora.q_proj.a`;
  * the pass-gate tables carry their own axis, `loop.gate_slots` = max_passes-1 = 7, and there is no
    `loop.gate_rank` (that key belongs to the retired Flash-Next generation);
  * the base blocks are `qwen35`'s two kinds — gated-delta-net blocks (`ssm_*`, `attn_qkv`,
    `attn_gate`) and dense attention blocks (`attn_q/k/v/output`) in a `full_attention_interval`
    rhythm — with no experts, no QSA taps and no PLE table;
  * the foreign-key refusals this fixture must be able to produce are the Flash-Next ones
    (`dflash_bridges.*`, `hyper.*`, `alpha_rstd`, `mixer_phi_*`), i.e. exactly the tensors a
    renamed qwen4exp_loop artifact would carry.

Shapes follow the engine, not the checkpoint: `T_gguf(name, ne)` writes a tensor whose GGUF `ne` is
`ne`, i.e. `[in, out]` for a matmul — the torch checkpoint header stores the same matrix as
`[out, in]`, which is why the reference's `entry_a [128, 10240]` is GGUF `{10240, 128}`.

Both files share the bytes of every trunk tensor; the loop file only renames the MTP block (it moves
behind the pass slots) and adds the adapter. Sizes are tiny on purpose: the tests compare logits and
read structure, they do not need a real model.
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import numpy as np  # noqa: E402
import gguf         # noqa: E402

# --------------------------------------------------------------------------------------------- dims
CFG = dict(
    hidden_size=64,             # n_embd
    vocab_size=260,             # 3 specials + 256 GPT-2 byte tokens + 1 merged
    intermediate_size=128,      # n_ff
    num_attention_heads=4,
    head_dim=8,                 # n_embd_head_k
    num_key_value_heads=2,
    max_position_embeddings=256,
    rope_theta=1_000_000.0,
    rms_norm_eps=1e-6,
    partial_rotary_factor=1.0,
    # gated delta net, in the names qwen35.cpp reads them under
    ssm_conv_kernel=4,
    ssm_state_size=8,           # head_v_dim = head_k_dim
    ssm_num_key_heads=4,        # LLM_KV_SSM_GROUP_COUNT   -> key_dim   = 8*4  = 32
    ssm_num_value_heads=8,      # LLM_KV_SSM_TIME_STEP_RANK-> value_dim = 8*8  = 64, dt rank too;
                                # a multiple of the key heads, because the split code uses
                                # head_ratio = n_v / n_k (llama-model.cpp, TAG_SPLIT_QGATE_QWEN)
)
CFG["key_dim"]   = CFG["ssm_state_size"] * CFG["ssm_num_key_heads"]
CFG["value_dim"] = CFG["ssm_state_size"] * CFG["ssm_num_value_heads"]
CFG["conv_dim"]  = 2 * CFG["key_dim"] + CFG["value_dim"]     # attn_qkv out, conv in
CFG["q_dim"]     = CFG["num_attention_heads"] * CFG["head_dim"]
CFG["q_gate_dim"] = 2 * CFG["q_dim"]                         # attn_output_gate is folded into q
CFG["kv_dim"]    = CFG["num_key_value_heads"] * CFG["head_dim"]

ARCH_BASE = "qwen35"
ARCH_LOOP = "qwen35_loop"


def pseudo(name: str, ne) -> np.ndarray:
    """Deterministic weights from the tensor name, in ENGINE order ne = [in, out].

    The same name gives the same bytes in both files, so a base/loop logit comparison is a
    comparison of the same weights (SPEC R1/R2) and not of two random draws.
    """
    h = hashlib.blake2b(name.encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(h, "big"))
    return rng.standard_normal(tuple(reversed(ne))).astype(np.float32) * 0.02


def gpt2_byte_encoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


MERGE = ("\u0100", "\u0101")
MERGED = MERGE[0] + MERGE[1]


def vocab_tokens():
    enc = gpt2_byte_encoder()
    return ["<unk>", "<s>", "</s>"] + [enc[b] for b in range(256)] + [MERGED]


def add_vocab(w):
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(vocab_tokens())
    w.add_token_types([gguf.TokenType.CONTROL] * 3 + [gguf.TokenType.NORMAL] * 257)
    w.add_token_merges([f"{MERGE[0]} {MERGE[1]}"])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)


def is_recr(il, interval):
    """qwen35's own rule, which is what the loader falls back to for these files."""
    return (il + 1) % interval != 0


def block_tensors(il, recr):
    """The trunk tensors qwen35.cpp asks for, in GGUF `ne` order."""
    H, ff = CFG["hidden_size"], CFG["intermediate_size"]
    t = {
        f"blk.{il}.attn_norm.weight":      [H],
        f"blk.{il}.post_attention_norm.weight": [H],
        f"blk.{il}.ffn_gate.weight":       [H, ff],
        f"blk.{il}.ffn_down.weight":       [ff, H],
        f"blk.{il}.ffn_up.weight":         [H, ff],
    }
    if recr:
        t.update({
            f"blk.{il}.attn_qkv.weight":   [H, CFG["conv_dim"]],
            f"blk.{il}.attn_gate.weight":  [H, CFG["value_dim"]],
            f"blk.{il}.ssm_conv1d.weight": [CFG["ssm_conv_kernel"], CFG["conv_dim"]],
            f"blk.{il}.ssm_dt.bias":       [CFG["ssm_num_value_heads"]],
            f"blk.{il}.ssm_a":             [CFG["ssm_num_value_heads"]],
            f"blk.{il}.ssm_beta.weight":   [H, CFG["ssm_num_value_heads"]],
            f"blk.{il}.ssm_alpha.weight":  [H, CFG["ssm_num_value_heads"]],
            f"blk.{il}.ssm_norm.weight":   [CFG["ssm_state_size"]],
            f"blk.{il}.ssm_out.weight":    [CFG["value_dim"], H],
        })
    else:
        t.update({
            f"blk.{il}.attn_q.weight":     [H, CFG["q_gate_dim"]],
            f"blk.{il}.attn_k.weight":     [H, CFG["kv_dim"]],
            f"blk.{il}.attn_v.weight":     [H, CFG["kv_dim"]],
            f"blk.{il}.attn_output.weight": [CFG["q_dim"], H],
            f"blk.{il}.attn_q_norm.weight": [CFG["head_dim"]],
            f"blk.{il}.attn_k_norm.weight": [CFG["head_dim"]],
        })
    return t


def mtp_tensors(il):
    H = CFG["hidden_size"]
    t = block_tensors(il, recr=False)
    t.update({
        f"blk.{il}.nextn.eh_proj.weight":  [2 * H, H],
        f"blk.{il}.nextn.enorm.weight":    [H],
        f"blk.{il}.nextn.hnorm.weight":    [H],
        f"blk.{il}.nextn.shared_head_norm.weight": [H],
    })
    return t


def meta(w, arch, block_count, interval, mtp):
    H = CFG["hidden_size"]
    w.add_name(f"qwen35-loop-fixture-{arch}")
    w.add_file_type(int(gguf.LlamaFileType.ALL_F32))
    w.add_context_length(CFG["max_position_embeddings"])
    w.add_embedding_length(H)
    w.add_block_count(block_count)
    w.add_feed_forward_length(CFG["intermediate_size"])
    w.add_head_count(CFG["num_attention_heads"])
    w.add_head_count_kv(CFG["num_key_value_heads"])
    w.add_key_length(CFG["head_dim"])
    w.add_value_length(CFG["head_dim"])
    w.add_rope_dimension_count(int(CFG["head_dim"] * CFG["partial_rotary_factor"]))
    w.add_rope_dimension_sections([CFG["head_dim"] // 4, CFG["head_dim"] // 4,
                                   CFG["head_dim"] // 4, CFG["head_dim"] // 4])
    w.add_rope_freq_base(CFG["rope_theta"])
    w.add_layer_norm_rms_eps(CFG["rms_norm_eps"])
    w.add_full_attention_interval(interval)          # the artifact's own way of saying it
    w.add_ssm_conv_kernel(CFG["ssm_conv_kernel"])
    w.add_ssm_state_size(CFG["ssm_state_size"])
    # ssm.inner_size is d_inner in the graph, and build_layer_attn_linear sets
    # conv_channels = d_inner + 2*n_group*d_state, which has to land on the tensor's conv_dim
    # = 2*key_dim + value_dim. So d_inner == value_dim, not conv_dim (real 27B: 128*48 = 6144).
    w.add_ssm_inner_size(CFG["value_dim"])
    w.add_ssm_time_step_rank(CFG["ssm_num_value_heads"])
    w.add_ssm_group_count(CFG["ssm_num_key_heads"])
    if mtp:
        w.add_nextn_predict_layers(1)
    add_vocab(w)


def sites(il, recr):
    """(site, in_dim, out_dim) of every LoRA site of a block, spec §8.1's names.

    `gate` is the checkpoint's out_proj, i.e. the gated-delta-net output (engine ssm_out): its
    lora_a has the value_dim input, which is what the shipped header says
    (`core_steps.0.layer.linear_attn.out_proj.lora_a [16, 6144]` against
    `ssm_out.weight {6144, 5120}`). The dense blocks use q/k/v/o.
    """
    H, ff = CFG["hidden_size"], CFG["intermediate_size"]
    if recr:
        return [("qkv", H, CFG["conv_dim"]), ("ra", H, CFG["ssm_num_value_heads"]),
                ("rb", H, CFG["ssm_num_value_heads"]), ("gate", CFG["value_dim"], H),
                ("up", H, ff), ("down", ff, H)]
    return [("q", H, CFG["q_gate_dim"]), ("k", H, CFG["kv_dim"]), ("v", H, CFG["kv_dim"]),
            ("o", CFG["q_dim"], H), ("up", H, ff), ("down", ff, H)]


def adapter_tensors(args, ranks):
    """The adapter as tensors, keyed by the spec-literal GGUF name. Yields (name, ne)."""
    H, G, R = CFG["hidden_size"], args.gate_slots, ranks["lora"]
    er, mr = ranks["entry"], ranks["mixer"]
    core0, coda0 = args.core_start, args.core_start + args.n_core

    yield "loop_entry_norm_s", [H]
    yield "loop_entry_norm_a", [H]
    for g in ("g_state", "g_mix"):
        yield f"loop_entry_{g}_base", [H]
        yield f"loop_entry_{g}_pass", [H, G]
        yield f"loop_entry_{g}_rem",  [H, G]
    yield "loop_entry_a", [2 * H, er]        # 2H: [s; a] concatenated, so no hc factor here
    yield "loop_entry_b", [er, H]

    for n in range(args.n_core):
        il = core0 + n
        p = f"blk.{il}.loop_mix_"
        yield p + "norm", [H]
        yield p + "gamma", [H]
        yield p + "delta_kappa", [H]
        for g in ("gamma", "dkappa"):
            yield p + g + "_pass", [H, G]
            yield p + g + "_rem",  [H, G]
        yield p + "a", [H, mr]
        yield p + "b", [mr, H]

    def leaves(il, recr, gates):
        for site, d_in, d_out in sites(il, recr):
            p = f"blk.{il}.lora_{site}_"
            yield p + "a", [d_in, R]
            yield p + "b", [R, d_out]
            if gates:
                yield p + "pass", [R, G]
                yield p + "rem",  [R, G]

    for n in range(args.n_core):
        il = core0 + n
        yield from leaves(il, is_recr(il, args.interval), True)
    for n in range(args.n_coda_lora):
        il = coda0 + n
        yield from leaves(il, is_recr(il, args.interval), False)

    if args.mutate == "dflash":
        for lid in (core0 + 1, core0 + 2):
            yield f"dflash_bridges.layer_{lid}.norm.weight", [H]
            yield f"dflash_bridges.layer_{lid}.proj_a", [H, 16]
            yield f"dflash_bridges.layer_{lid}.proj_b", [16, H]
    if args.mutate == "hyper-tensor":
        # the HyperConnection streams of the Flash-Next schema, verbatim names: this base has one
        # stream, so a file that carries them was not converted for it (R6)
        for leaf in ("pre", "post", "base", "alpha", "delta_pass", "delta_rem"):
            yield f"blk.{core0}.hyper.{leaf}", [H, 4]
    if args.mutate == "alpha-rstd":
        yield f"blk.{core0}.alpha_rstd", [H]
    if args.mutate == "mixer-phi":
        for leaf in ("h", "x", "o"):
            yield f"blk.{core0}.mixer_phi_{leaf}", [H, 4]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-base", type=int, default=4)
    ap.add_argument("--n-core", type=int, default=4)
    ap.add_argument("--n-coda", type=int, default=4)
    ap.add_argument("--interval", type=int, default=4)
    ap.add_argument("--core-start", type=int, default=4)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--max-passes", type=int, default=8)
    ap.add_argument("--gate-slots",type=int, default=7)
    ap.add_argument("--entry-rank", type=int, default=128)
    ap.add_argument("--mixer-rank", type=int, default=128)
    ap.add_argument("--lora-rank",  type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--coda-lora-layers", type=int, default=None)
    ap.add_argument("--t-max", type=int, default=None, help="omit the key (v3) or write it (v3.1)")
    ap.add_argument("--varying", choices=("yes", "no", "absent"), default="no",
                    help="loop.varying: the 27B adapter runs one weight bank for every core pass, so "
                         "the schema's own value is false; yes and absent are negative cases (R6)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--wide", action="store_true",
                    help="also write <out>.wide.gguf: a plain qwen35 file whose trunk is the loop "
                         "file's slot space, so its state geometry is the reference for the slots")
    ap.add_argument("--no-vary", action="store_true")   # alias for --varying absent
    ap.add_argument("--no-rank-keys", action="store_true")
    ap.add_argument("--mutate", default="none")
    # LoopCD (SPEC 4). Every one of these defaults to "the key is absent", which is
    # the shipped artifact's state: ckpt_final carries no loop.cd_* key at all, so the vendor's
    # own values are what an armless file has to resolve to. Writing them here is the only way a
    # test can name an arm (omega 0 explicit, ref "first", the match off, thinking off) instead
    # of relying on a default.
    ap.add_argument("--cd-omega", type=float, default=None, help="absent = the vendor's 0.15")
    ap.add_argument("--cd-ref", default=None, help="absent = the vendor's 'prev'")
    ap.add_argument("--cd-rms-match", choices=("yes", "no"), default=None)
    ap.add_argument("--cd-rms-match-key", choices=("cd_rms_match", "loop_cd_rms_match"),
                    default="cd_rms_match",
                    help="the doubled name is the qwen4exp converter's; both are read")
    ap.add_argument("--cd-thinking", choices=("yes", "no"), default=None)
    ap.add_argument("--cd-outlier", type=float, default=None, help="reserved rail (D-5), never wired")
    ap.add_argument("--riccati", type=float, default=None, help="reserved rail (D-5), never wired")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.no_vary:
        args.varying = "absent"
    mtp = not args.no_mtp
    args.n_coda_lora = args.n_coda if args.coda_lora_layers is None else args.coda_lora_layers
    n_phys = args.n_base + args.n_core + args.n_coda

    # the base file: plain qwen35, n_phys trunk blocks plus the MTP block
    base = Path(args.out).with_suffix(".base.gguf")
    tensors = {"token_embd.weight": [CFG["hidden_size"], CFG["vocab_size"]],
               "output_norm.weight": [CFG["hidden_size"]],
               "output.weight": [CFG["hidden_size"], CFG["vocab_size"]]}
    for il in range(n_phys):
        tensors.update(block_tensors(il, is_recr(il, args.interval)))
    body = {}
    for name, ne in tensors.items():
        body[name] = pseudo(name, ne)
    mtp_il = n_phys
    mtp_map = mtp_tensors(mtp_il) if mtp else {}
    for name, ne in mtp_map.items():
        body[name] = pseudo(name, ne)

    w = gguf.GGUFWriter(base, ARCH_BASE)
    meta(w, ARCH_BASE, n_phys + (1 if mtp else 0), args.interval, mtp)
    for name, arr in body.items():
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    # the loop file: the base file's bytes plus the adapter, in the artifact's own numbering - the
    # trunk rows and the MTP block keep the indices the qwen35 file has (§1.3: a main GGUF that
    # already carries blk.64.*), because the slot space is a load-time expansion (§5, patch 0137's
    # "no new cache type"), not something a converter writes. A file that carried n_slot block rows
    # would be a physically unrolled model, and the engine would read row 40 for a 13-row trunk.
    out = Path(args.out)
    w = gguf.GGUFWriter(out, ARCH_LOOP)
    n_slot = n_phys + (args.max_passes - 1) * args.n_core   # only the wide file spells the slots out
    meta(w, ARCH_LOOP, n_phys + (1 if mtp else 0), args.interval, mtp)

    ranks = dict(entry=args.entry_rank, mixer=args.mixer_rank, lora=args.lora_rank)

    # one wrong rank at one site, which is what the loader has to catch and name (R6): the adapter's
    # rank is per-tensor, so a mismatch shows up as a shape that cannot be multiplied with the base.
    def rank_of(name, ne):
        m = args.mutate
        if m == "bad-rank-a" and name.endswith(".lora_qkv_a"):
            return [ne[0], ne[1] + 8]
        if m == "bad-rank-b" and name.endswith(".lora_up_b"):
            return [ne[0] + 8, ne[1]]
        if m == "bad-rank-entry" and name == "loop_entry_a":
            return [ne[0], ne[1] + 8]
        if m == "bad-rank-mixer" and name.endswith("loop_mix_b"):
            return [ne[0] + 8, ne[1]]
        if m == "bad-gate-width" and (name.endswith("_pass") or name.endswith("_rem")):
            return [ne[0], ne[1] + 1]
        return ne

    written = 0
    for name, arr in body.items():
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
        written += 1

    if args.mutate != "skip-loop-tensors":
        for name, ne in adapter_tensors(args, ranks):
            ne = rank_of(name, ne)
            arr = pseudo(name, ne)
            if args.mutate == "zero-adapter":
                # R5's "zero adapter" is the adapter as the reference initialises it, tensor for
                # tensor (looped_qwen38.py:345-430, :463-464, :544-555):
                #   - every gate table zero and every gate's base vector zero, so the entry's
                #     tanh(gs) * (s_hat - af) and the mixer's g * delta and dk * x all vanish; a
                #     non-zero base would leave the term standing, which is not the identity;
                #   - every LoRA B zero, which is the reference's init and the only thing that makes
                #     the branch vanish, because the LoRA gate is 1-centred (SPEC 3.4: gate =
                #     1 + pass_delta[pi] + rem_delta[ri]) and a zero table leaves it at 1. The sites
                #     are named blk.N.lora_<site>_b, so the leaf, not a suffix of the whole name.
                # entry_a, mix_a, mix_b, the norms and the LoRA A stay non-zero: the shapes are still
                # read and every adapter matmul still runs, it only contributes nothing.
                leaf = name.rsplit("_", 1)[-1]
                # "gamma" and "kappa" are the mixer's own base vectors (blk.N.loop_mix_gamma,
                # blk.N.loop_mix_delta_kappa): the gate is base + pass[pe] + rem[re], so a non-zero
                # base is a live gate and the mixer moves the stream.
                inert = (leaf in ("pass", "rem", "base", "gamma", "kappa")
                         or (leaf == "b" and "lora_" in name)
                         or name == "loop_entry_b")
                if inert:
                    arr = np.zeros(tuple(reversed(ne)), dtype=np.float32)
            w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
            written += 1

    U, F = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.FLOAT32
    if args.mutate != "skip-loop-keys":
        start, end = args.core_start, args.core_start + args.n_core
        count = args.count
        maxp  = args.max_passes
        gs    = args.gate_slots
        coda  = args.n_coda_lora
        m = args.mutate
        if m == "bad-count":
            count = maxp + 1
        elif m == "count-eq-max":
            count = maxp
        elif m == "count1":
            count = 1
        if m == "bad-start":
            start = 1   # off the full_attention_interval period (SPEC 3)
        if m == "bad-end":
            end = start
        if m == "bad-coda":
            coda = (n_phys - end) + 1
        if m == "bad-slots":
            gs = maxp
        kv = {
            "loop.start": (start, U), "loop.end": (end, U), "loop.count": (count, U),
            "loop.max_passes": (maxp, U), "loop.gate_slots": (gs, U),
            "loop.entry_rank": (ranks["entry"], U), "loop.mixer_rank": (ranks["mixer"], U),
            "loop.lora_rank": (ranks["lora"], U), "loop.lora_alpha": (args.lora_alpha, F),
            "loop.coda_lora_layers": (coda, U),
        }
        if m == "no-loop-count":
            del kv["loop.count"]
        if m in ("only-gate-rank", "no-rank-keys"):
            for k in ("loop.entry_rank", "loop.mixer_rank", "loop.lora_rank"):
                kv.pop(k, None)
            if m == "only-gate-rank":
                kv["loop.gate_rank"] = (ranks["lora"], U)   # the retired key: must not be read
        if args.t_max is not None:
            kv["loop.t_max"] = (args.t_max, U)
        if m == "varying-true":
            kv["loop.varying"] = (True, gguf.GGUFValueType.BOOL)
        if args.varying == "yes":
            kv["loop.varying"] = (True, gguf.GGUFValueType.BOOL)
        elif args.varying == "no" and m != "varying-true":
            kv["loop.varying"] = (False, gguf.GGUFValueType.BOOL)
        for k, (v, vt) in kv.items():
            w.add_key_value(f"{ARCH_LOOP}.{k}", v, vt)
        if m == "hyper-key":
            w.add_key_value(f"{ARCH_LOOP}.loop.hc_count", 4, U)
        if m == "mixer-phi":
            w.add_key_value(f"{ARCH_LOOP}.mixer_phi_channels", 4, U)
        # The LoopCD keys. "cd-keys" is 0414's arm: the file carries them and this patch's loader
        # must still load it. The --cd-* flags are 43's arms, and they win over the mutate so an arm
        # can name the same key the legacy arm writes.
        S = gguf.GGUFValueType.STRING
        cd = {}
        if m == "cd-keys":
            cd["loop.cd_omega"] = (0.15, F)
            cd["loop.cd_ref"]   = ("same", S)      # not one of first/prev: the reference's else-arm
        if args.cd_omega is not None:
            cd["loop.cd_omega"] = (args.cd_omega, F)
        if args.cd_ref is not None:
            cd["loop.cd_ref"] = (args.cd_ref, S)
        if args.cd_rms_match is not None:
            key = "loop.cd_rms_match" if args.cd_rms_match_key == "cd_rms_match" else "loop.loop_cd_rms_match"
            cd[key] = (args.cd_rms_match == "yes", gguf.GGUFValueType.BOOL)
        if args.cd_thinking is not None:
            cd["loop.cd_thinking"] = (args.cd_thinking == "yes", gguf.GGUFValueType.BOOL)
        if args.cd_outlier is not None:
            cd["loop.cd_outlier_thresh"] = (args.cd_outlier, F)
        if args.riccati is not None:
            cd["loop.riccati_rho_guard"] = (args.riccati, F)
        for k, (v, vt) in cd.items():
            w.add_key_value(f"{ARCH_LOOP}.{k}", v, vt)

    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    if args.wide:
        # the same weights the slot rows alias, laid out as an ordinary qwen35 trunk: block i of this
        # file is what slot i of the loop file runs. If the loop file's slots did not carry their
        # source layer's kind, its recurrent state would not be this size.
        wide = out.with_suffix(".wide.gguf")
        w = gguf.GGUFWriter(wide, ARCH_BASE)
        meta(w, ARCH_BASE, n_slot + (1 if mtp else 0), args.interval, mtp)
        H = CFG["hidden_size"]
        n_wide = 0
        for name, ne in (("token_embd.weight", [H, CFG["vocab_size"]]),
                         ("output_norm.weight", [H]),
                         ("output.weight", [H, CFG["vocab_size"]])):
            w.add_tensor(name, pseudo(name, ne), raw_dtype=gguf.GGMLQuantizationType.F32)
            n_wide += 1
        for il in range(n_slot):
            for name, ne in block_tensors(il, is_recr(il, args.interval)).items():
                w.add_tensor(name, pseudo(name, ne), raw_dtype=gguf.GGMLQuantizationType.F32)
                n_wide += 1
        if mtp:
            for name, ne in mtp_tensors(n_slot).items():
                w.add_tensor(name, pseudo(name, ne), raw_dtype=gguf.GGMLQuantizationType.F32)
                n_wide += 1
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        print(f"wide={wide} n_slot={n_slot} tensors_wide={n_wide}")

    print(f"base={base} loop={out} n_phys={n_phys} n_slot={n_slot} tensors_loop={written} "
          f"mutate={args.mutate}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
