#!/usr/bin/env python3
"""Lossless converter from Fermion-Research Neutrino-2 FV51MAC1 weights
(`neutrino-2-mac.weights` + `tokenizer.json` + `chat_template.jinja`)
to a ~4.8 GB lossless GGUF (`general.architecture = inkling2_loop`,
`inkling2_loop.fv51 = true`) using native FV51 block-quant types
(NF4_FV51=44, NF5_FV51=45, NF3_FV51=46) and untiled server-order
trellis payloads.

Zero re-quantization loss; zero bloat back to 16 GB.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neutrino2_ref as n2r

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10

# GGML tensor types matching arcint llama.cpp
GGML_TYPE_F32      = 0
GGML_TYPE_F16      = 1
GGML_TYPE_I8       = 24
GGML_TYPE_I32      = 26
GGML_TYPE_NF4_FV51 = 44  # 128 weights = f16 d (2B) + qs[64] (66B)
GGML_TYPE_NF5_FV51 = 45  #  64 weights = f16 d (2B) + lo[32] + hi[8] (42B)
GGML_TYPE_NF3_FV51 = 46  # 128 weights = f16 d (2B) + lo2[32] + hi1[16] (50B)


def pack_nf4_from_mac(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> bytes:
    """Repack TG=32 tiled 4-bit FV51MAC1 tensor (g=128) into contiguous block_nf4_fv51."""
    assert C % 128 == 0 and R % 32 == 0
    ng = C // 128
    # Untile pay: (R//32, C//32, 32, 16) -> (R, C//2) -> (R, ng, 64)
    pay = n2r.untile_4bit_pay(pay_flat, R, C, tg=32).reshape(R, ng, 64)
    sc = np.ascontiguousarray(n2r.untile_sc(sc_flat, R, ng, tg=32), dtype=np.float16).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 66), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:] = pay
    return out.tobytes()


def pack_nf4_from_rowmajor(q4_q: np.ndarray, q4_sc: np.ndarray, R: int, C: int) -> bytes:
    """Repack row-major 4-bit embed tensor (g=128) into contiguous block_nf4_fv51."""
    assert C % 128 == 0
    ng = C // 128
    pay = q4_q.reshape(R, ng, 64)
    sc = np.ascontiguousarray(q4_sc.reshape(R, ng), dtype=np.float16).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 66), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:] = pay
    return out.tobytes()


def pack_nf5_from_mac(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> bytes:
    """Repack TG=32 tiled 5-bit split-plane 4+1 FV51MAC1 tensor (g=64) into block_nf5_fv51."""
    assert C % 64 == 0 and R % 32 == 0
    ng = C // 64
    # pay_flat is (R//32, ng, 1280): lo0(32,16) + lo1(32,16) + hi(32,8)
    t = pay_flat.reshape(R // 32, ng, 1280)
    lo0 = t[:, :, :512].reshape(R // 32, ng, 32, 16)
    lo1 = t[:, :, 512:1024].reshape(R // 32, ng, 32, 16)
    hi  = t[:, :, 1024:].reshape(R // 32, ng, 32, 8)
    lo  = np.concatenate([lo0, lo1], axis=3).transpose(0, 2, 1, 3).reshape(R, ng, 32)
    hi_u = hi.transpose(0, 2, 1, 3).reshape(R, ng, 8)
    sc = np.ascontiguousarray(n2r.untile_sc(sc_flat, R, ng, tg=32), dtype=np.float16).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 42), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:34] = lo
    out[:, :, 34:42] = hi_u
    return out.tobytes()


def pack_nf3_from_mac(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> bytes:
    """Repack TG=32 tiled 3-bit split-plane 2+1 FV51MAC1 tensor (g=128) into block_nf3_fv51."""
    assert C % 128 == 0 and R % 32 == 0
    ng = C // 128
    # pay_flat is (R//32, ng, 1536): lo2_0(32,16) + lo2_1(32,16) + hi1(32,16)
    t = pay_flat.reshape(R // 32, ng, 1536)
    lo0 = t[:, :, :512].reshape(R // 32, ng, 32, 16)
    lo1 = t[:, :, 512:1024].reshape(R // 32, ng, 32, 16)
    hi  = t[:, :, 1024:].reshape(R // 32, ng, 32, 16)
    lo  = np.concatenate([lo0, lo1], axis=3).transpose(0, 2, 1, 3).reshape(R, ng, 32)
    hi_u = hi.transpose(0, 2, 1, 3).reshape(R, ng, 16)
    sc = np.ascontiguousarray(n2r.untile_sc(sc_flat, R, ng, tg=32), dtype=np.float16).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 50), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:34] = lo
    out[:, :, 34:50] = hi_u
    return out.tobytes()


def pack_nf3_from_rowmajor_bitstream(q3_q: np.ndarray, q3_sc: np.ndarray, R: int, C: int) -> bytes:
    """Repack row-major LSB-first 3-bit bitstream (embed.q3_q, g=128) into block_nf3_fv51."""
    assert C % 128 == 0
    ng = C // 128
    # Process in chunks to keep RAM tiny; 128*3 = 384 bits = 48 bytes per block
    # Unpack 3-bit codes per 48-byte block: 3 bytes -> 8 codes of 3 bits (LSB-first)
    raw = q3_q.reshape(R, ng, 16, 3).astype(np.uint32)
    w24 = raw[:, :, :, 0] | (raw[:, :, :, 1] << 8) | (raw[:, :, :, 2] << 16)
    # Extract 8 codes of 3 bits from each 24-bit word -> (R, ng, 16, 8) -> (R, ng, 128)
    shifts = np.arange(8, dtype=np.uint32) * 3
    codes = ((w24[:, :, :, None] >> shifts[None, None, None, :]) & 7).reshape(R, ng, 128).astype(np.uint8)
    lo2_vals = codes & 3
    hi1_vals = (codes >> 2) & 1
    # Pack lo2 (4 codes per byte, LSB-first) -> (R, ng, 32)
    l4 = lo2_vals.reshape(R, ng, 32, 4)
    lo2_b = (l4[:, :, :, 0] | (l4[:, :, :, 1] << 2) | (l4[:, :, :, 2] << 4) | (l4[:, :, :, 3] << 6)).astype(np.uint8)
    # Pack hi1 (8 bits per byte, LSB-first) -> (R, ng, 16)
    h8 = hi1_vals.reshape(R, ng, 16, 8)
    hi1_b = np.zeros((R, ng, 16), dtype=np.uint8)
    for b in range(8):
        hi1_b |= (h8[:, :, :, b] << b)
    sc = np.ascontiguousarray(q3_sc.reshape(R, ng), dtype=np.float16).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 50), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:34] = lo2_b
    out[:, :, 34:50] = hi1_b
    return out.tobytes()


class GGUFWriter:
    def __init__(self, path: Path):
        self.path = path
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, int, object]] = []  # name, ggml_ne, ggml_type, nbytes, producer

    @staticmethod
    def _enc_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_str(self, k: str, v: str):
        self.kvs.append((k, GGUF_TYPE_STRING, self._enc_str(v)))

    def add_u32(self, k: str, v: int):
        self.kvs.append((k, GGUF_TYPE_UINT32, struct.pack("<I", int(v))))

    def add_i32(self, k: str, v: int):
        self.kvs.append((k, GGUF_TYPE_INT32, struct.pack("<i", int(v))))

    def add_f32(self, k: str, v: float):
        self.kvs.append((k, GGUF_TYPE_FLOAT32, struct.pack("<f", float(v))))

    def add_bool(self, k: str, v: bool):
        self.kvs.append((k, GGUF_TYPE_BOOL, struct.pack("<B", 1 if v else 0)))

    def add_arr_u32(self, k: str, vals: list[int]):
        buf = struct.pack("<IQ", GGUF_TYPE_UINT32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, buf))

    def add_arr_i32(self, k: str, vals: list[int]):
        buf = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, buf))

    def add_arr_bool(self, k: str, vals: list[bool]):
        buf = struct.pack("<IQ", GGUF_TYPE_BOOL, len(vals)) + bytes(1 if x else 0 for x in vals)
        self.kvs.append((k, GGUF_TYPE_ARRAY, buf))

    def add_arr_str(self, k: str, vals: list[str]):
        parts = [struct.pack("<IQ", GGUF_TYPE_STRING, len(vals))]
        for s in vals:
            parts.append(self._enc_str(s))
        self.kvs.append((k, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_tensor(self, name: str, ggml_ne: tuple[int, ...], ggml_type: int, nbytes: int, producer):
        self.tensors.append((name, ggml_ne, ggml_type, nbytes, producer))

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Precompute offsets aligned to GGUF_DEFAULT_ALIGNMENT
        offsets = []
        cur_off = 0
        for _, _, _, nbytes, _ in self.tensors:
            offsets.append(cur_off)
            cur_off = (cur_off + nbytes + GGUF_DEFAULT_ALIGNMENT - 1) // GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT

        with open(self.path, "wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs)))
            for k, t, payload in self.kvs:
                f.write(self._enc_str(k))
                f.write(struct.pack("<I", t))
                f.write(payload)
            for (name, ne, tt, _nb, _prod), off in zip(self.tensors, offsets):
                f.write(self._enc_str(name))
                f.write(struct.pack("<I", len(ne)))
                for d in ne:
                    f.write(struct.pack("<Q", int(d)))
                f.write(struct.pack("<IQ", tt, off))
            # Pad to alignment
            pos = f.tell()
            pad = (GGUF_DEFAULT_ALIGNMENT - (pos % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)
            data_start = f.tell()
            for idx, ((name, ne, tt, nbytes, prod), off) in enumerate(zip(self.tensors, offsets)):
                assert f.tell() == data_start + off, f"offset mismatch at {name}: {f.tell()} vs {data_start + off}"
                raw = prod()
                assert len(raw) == nbytes, f"{name}: produced {len(raw)} bytes != expected {nbytes}"
                f.write(raw)
                rem = (GGUF_DEFAULT_ALIGNMENT - (nbytes % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
                if rem:
                    f.write(b"\x00" * rem)
        return self.path.stat().st_size


def load_tokenizer(model_dir: Path):
    tj = json.load(open(model_dir / "tokenizer.json", "r", encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    max_id = max(max(vocab.values()), max(t["id"] for t in added))
    n_vocab = max_id + 1
    tokens = [""] * n_vocab
    token_types = [1] * n_vocab  # 1 = NORMAL, 3 = CONTROL
    for tok, tid in vocab.items():
        tokens[tid] = tok
    for t in added:
        tid = t["id"]
        tokens[tid] = t["content"]
        token_types[tid] = 3 if t.get("special", False) else 4  # 3=CONTROL, 4=USER_DEFINED
    merges = []
    for m in tj["model"]["merges"]:
        merges.append(" ".join(m) if isinstance(m, list) else str(m))
    chat_tpl = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
    return tokens, token_types, merges, chat_tpl


def convert(model_dir: Path, out_path: Path):
    t0 = time.time()
    weights_path = model_dir / "neutrino-2-mac.weights"
    cont = n2r.Container(weights_path)
    assert cont.magic == b"FV51MAC1"
    tc = cont.header["config"]["text_config"]
    hm = cont.header["head_meta"]
    em = cont.header["embed_meta"]

    n_layer = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    n_ff_exp = int(tc["intermediate_size"])
    n_expert = int(tc["n_routed_experts"])
    n_expert_used = int(tc["num_experts_per_tok"])
    vocab_padded = int(tc["vocab_size"])
    local_ids = set(tc["local_layer_ids"])
    swa_pattern = [i in local_ids for i in range(n_layer)]

    tokens, token_types, merges, chat_tpl = load_tokenizer(model_dir)
    vocab_unpadded = len(tokens)
    assert vocab_unpadded == 200058

    w = GGUFWriter(out_path)
    # General metadata
    w.add_str("general.architecture", "inkling2_loop")
    w.add_str("general.type", "model")
    w.add_str("general.name", "Neutrino-2")
    w.add_str("general.basename", "Neutrino-2")
    w.add_str("general.size_label", "128x1.8B")
    w.add_u32("general.quantization_version", 2)
    w.add_f32("general.sampling.temp", 1.0)
    w.add_u32("general.sampling.top_k", 50)
    w.add_f32("general.sampling.top_p", 1.0)
    w.add_f32("general.sampling.min_p", 0.0)

    # Architecture metadata (exact inkling2_loop schema + fv51 flag)
    P = "inkling2_loop."
    w.add_bool(P + "fv51", True)
    w.add_u32(P + "block_count", n_layer)
    w.add_u32(P + "context_length", 131072)
    w.add_u32(P + "embedding_length", n_embd)
    w.add_u32(P + "feed_forward_length", n_ff_exp)
    w.add_arr_u32(P + "attention.head_count", [n_head] * n_layer)
    w.add_arr_u32(P + "attention.head_count_kv", [n_head_kv] * n_layer)
    w.add_f32(P + "attention.layer_norm_rms_epsilon", float(tc.get("rms_norm_eps", 1e-6)))
    w.add_u32(P + "expert_count", n_expert)
    w.add_u32(P + "expert_used_count", n_expert_used)
    w.add_u32(P + "attention.key_length", head_dim)
    w.add_u32(P + "attention.value_length", head_dim)
    w.add_u32(P + "vocab_size", vocab_padded)
    w.add_u32(P + "vocab_size_unpadded", vocab_unpadded)
    w.add_u32(P + "expert_feed_forward_length", n_ff_exp)
    w.add_u32(P + "attention.key_length_swa", head_dim)
    w.add_u32(P + "attention.value_length_swa", head_dim)
    w.add_u32(P + "rope.dimension_count", 0)
    w.add_u32(P + "attention.sliding_window", int(tc["sliding_window_size"]))
    w.add_arr_bool(P + "attention.sliding_window_pattern", swa_pattern)
    w.add_u32(P + "shortconv.l_cache", int(tc["sconv_kernel_size"]))
    lc = tc["loop_config"]
    w.add_f32(P + "expert_weights_scale", float(tc.get("route_scale", 8.0)))
    w.add_f32(P + "activation.situ_beta", float(tc.get("mlp_gate_softcap", 4.0)))
    w.add_f32(P + "activation.situ_linear_beta", float(tc.get("mlp_up_softcap", 25.0)))
    w.add_u32(P + "attn_res.block_size", int(tc["n_layers_per_attn_res_block"]))
    w.add_f32(P + "final_logit_softcapping", float(tc.get("final_logit_softcapping", 30.0)))
    w.add_u32(P + "attention.relative_length", int(tc["d_rel"]))
    w.add_u32(P + "attention.relative_extent", int(tc["rel_extent"]))
    w.add_f32(P + "attention.qk_clip", float(tc["qk_l2_clip_threshold"]))
    w.add_f32(P + "attention.relative_clip", float(tc["rel_l2_clip_threshold"]))
    w.add_u32(P + "attention.log_scale_floor", int(tc["log_scaling_n_floor"]))
    w.add_f32(P + "attention.log_scale_alpha", float(tc["log_scaling_alpha"]))
    w.add_u32(P + "loop.start", int(lc["core_start"]))
    w.add_u32(P + "loop.end", int(lc["core_end"]))
    w.add_u32(P + "loop.count", int(lc["num_passes"]))
    w.add_u32(P + "loop.gate_rank", int(lc["gate_rank"]))
    w.add_bool(P + "loop.varying", bool(lc.get("is_varloop", False)))

    # Tokenizer metadata
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "inkling2")
    w.add_arr_str("tokenizer.ggml.tokens", tokens)
    w.add_arr_i32("tokenizer.ggml.token_type", token_types)
    w.add_arr_str("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.eos_token_id", 200006)
    w.add_u32("tokenizer.ggml.padding_token_id", 199999)
    w.add_u32("tokenizer.ggml.eot_token_id", 200006)
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    w.add_bool("tokenizer.ggml.add_eos_token", False)
    w.add_bool("tokenizer.ggml.clean_spaces", False)
    w.add_str("tokenizer.chat_template", chat_tpl)

    # Helpers to register tensors lazily
    def add_np_f32(name: str, src_name: str, xform=None):
        arr0 = cont.blob(src_name).astype(np.float32)
        if xform is not None:
            arr0 = np.ascontiguousarray(xform(arr0), dtype=np.float32)
        else:
            arr0 = np.ascontiguousarray(arr0, dtype=np.float32)
        ne = tuple(reversed(arr0.shape))
        w.add_tensor(name, ne, GGML_TYPE_F32, arr0.nbytes, lambda a=arr0: a.tobytes())

    def add_np_f16(name: str, src_name: str, xform=None):
        arr0 = cont.blob(src_name).astype(np.float16)
        if xform is not None:
            arr0 = np.ascontiguousarray(xform(arr0), dtype=np.float16)
        else:
            arr0 = np.ascontiguousarray(arr0, dtype=np.float16)
        ne = tuple(reversed(arr0.shape))
        w.add_tensor(name, ne, GGML_TYPE_F16, arr0.nbytes, lambda a=arr0: a.tobytes())

    def add_raw_i8(name: str, src_name: str):
        e = cont.entry(src_name)
        ne = tuple(reversed(e["shape"]))
        w.add_tensor(name, ne, GGML_TYPE_I8, e["nbytes"], lambda s=src_name: cont.read(s))

    def add_raw_i32(name: str, src_name: str):
        e = cont.entry(src_name)
        ne = tuple(reversed(e["shape"]))
        w.add_tensor(name, ne, GGML_TYPE_I32, e["nbytes"], lambda s=src_name: cont.read(s))

    # Global standard inkling2 tensors
    add_np_f32("token_embd_norm.weight", "side.embed_tokens.embed_norm.weight")
    add_np_f32("output_norm.weight", "side.norm.weight")
    add_np_f32("output_res_query.weight", "side.final_input.query")

    # Global FV51 codebooks + tiered embed + tiered head
    add_raw_i8("fv51.exp_lut_i8", "exp_lut_i8")
    add_raw_i8("fv51.vocab_lut_i8", "vocab_lut_i8")

    # Embed tiers
    add_np_f32("fv51.embed.sg", "embed.sg")
    add_np_f32("fv51.embed.Q", "embed.Q")
    add_raw_i8("fv51.embed.tier", "embed.tier_of_tok")
    add_raw_i32("fv51.embed.row", "embed.row_of_tok")
    n_eq4 = int(cont.entry("embed.q4_q")["shape"][0])
    n_eq3 = int(cont.entry("embed.q3_q")["shape"][0])
    n_et  = int(cont.entry("embed.tail_al")["shape"][0])
    n_et0 = int(cont.entry("embed.t0_w")["shape"][0])
    w.add_tensor("fv51.embed.q4", (n_embd, n_eq4), GGML_TYPE_NF4_FV51, n_eq4 * (n_embd // 128) * 66,
                 lambda: pack_nf4_from_rowmajor(cont.blob("embed.q4_q"), cont.blob("embed.q4_sc"), n_eq4, n_embd))
    w.add_tensor("fv51.embed.q3", (n_embd, n_eq3), GGML_TYPE_NF3_FV51, n_eq3 * (n_embd // 128) * 50,
                 lambda: pack_nf3_from_rowmajor_bitstream(cont.blob("embed.q3_q"), cont.blob("embed.q3_sc"), n_eq3, n_embd))
    w.add_tensor("fv51.embed.tail_p", (4 * 126, n_et), GGML_TYPE_I8, n_et * 4 * 126,
                 lambda: cont.read("embed.tail_p"))
    add_np_f16("fv51.embed.tail_al", "embed.tail_al")
    add_np_f32("fv51.embed.t0", "embed.t0_w")

    # LM head tiers
    add_np_f32("fv51.head.sg", "head.sg")
    add_np_f32("fv51.head.Q", "head.Q")
    add_raw_i32("fv51.head.inv_perm", "head.inv_perm")
    n_ht1, n_ht2, n_ht3 = int(hm["n4"]), int(hm["n3"]), int(hm["nt"])
    n_ht0 = int(cont.entry("head.t0_w")["shape"][0])
    w.add_tensor("fv51.head.t1", (n_embd, n_ht1), GGML_TYPE_NF4_FV51, n_ht1 * (n_embd // 128) * 66,
                 lambda: pack_nf4_from_mac(cont.blob("head.t1_pay"), cont.blob("head.t1_sc"), n_ht1, n_embd))
    w.add_tensor("fv51.head.t2", (n_embd, n_ht2), GGML_TYPE_NF3_FV51, n_ht2 * (n_embd // 128) * 50,
                 lambda: pack_nf3_from_mac(cont.blob("head.t2_pay"), cont.blob("head.t2_sc"), n_ht2, n_embd))
    w.add_tensor("fv51.head.t3_p", (4 * 144, n_ht3), GGML_TYPE_I8, n_ht3 * 4 * 144,
                 lambda: n2r.untile_trellis_mac(cont.blob("head.t3_pay"), n_ht3, 4, 8).tobytes())
    add_np_f16("fv51.head.t3_al", "head.t3_al")
    add_np_f16("fv51.head.t0", "head.t0_w")

    # Preload small router_bias [24, 128] and message_input.query [12, 4, 2304]
    router_bias_all = cont.blob("router_bias").astype(np.float32)
    msg_q_all = cont.blob("side.message_input.query").astype(np.float32)
    loop_start = int(lc["core_start"])
    loop_end = int(lc["core_end"])

    # Per-layer tensors
    for i in range(n_layer):
        L = f"L{i:02d}"
        S = f"side.layers.{i}"
        B = f"blk.{i}"

        # Attention quantized weights (stored directly in NF4_FV51 or NF5_FV51, rotated space!)
        attn_map = [
            ("q",   "attn_q.weight",      3072, 2304),
            ("k",   "attn_k.weight",      1024, 2304),
            ("v",   "attn_v.weight",      1024, 2304),
            ("o",   "attn_output.weight", 2304, 3072),
            ("og",  "attn_gate.weight",   3072, 2304),
            ("rel", "attn_rel.weight",     384, 2304),
        ]
        for att, gname, R, C in attn_map:
            bits = int(cont.header["attn_bits"].get(f"{L}.{att}", 4))
            pnm = f"{L}.attn.{att}.pay"
            snm = f"{L}.attn.{att}.sc"
            if bits == 4:
                nb = R * (C // 128) * 66
                w.add_tensor(f"{B}.{gname}", (C, R), GGML_TYPE_NF4_FV51, nb,
                             lambda p=pnm, s=snm, rr=R, cc=C: pack_nf4_from_mac(cont.blob(p), cont.blob(s), rr, cc))
            elif bits == 5:
                nb = R * (C // 64) * 42
                w.add_tensor(f"{B}.{gname}", (C, R), GGML_TYPE_NF5_FV51, nb,
                             lambda p=pnm, s=snm, rr=R, cc=C: pack_nf5_from_mac(cont.blob(p), cont.blob(s), rr, cc))
            else:
                raise ValueError(f"Unsupported bits={bits} for {L}.{att}")

        # Optional EoRA (L06..L17 q and o)
        for att, gpref in (("q", "attn_q"), ("o", "attn_o")):
            anm = f"{L}.attn.{att}.eora_A"
            bnm = f"{L}.attn.{att}.eora_B"
            if anm in cont.entries:
                add_np_f16(f"{B}.{gpref}_eora_a.weight", anm)
                add_np_f16(f"{B}.{gpref}_eora_b.weight", bnm)

        # Layer rotations
        add_np_f32(f"{B}.fv51_attn_sg", f"{L}.sg.attn_in")
        add_np_f32(f"{B}.fv51_attn_q",  f"{L}.Q.attn_in")
        add_np_f32(f"{B}.fv51_o_sg",    f"{L}.sg.o_in")
        add_np_f32(f"{B}.fv51_o_q",     f"{L}.Q.o_in")
        add_np_f32(f"{B}.fv51_gu_sg",   f"{L}.sg.gu")
        add_np_f32(f"{B}.fv51_gu_q",    f"{L}.Q.gu")
        add_np_f32(f"{B}.fv51_dn_sg",   f"{L}.sg.dn")
        add_np_f32(f"{B}.fv51_dn_q",    f"{L}.Q.dn")

        # Standard inkling2 attention clips, sinks, rel bias, convs, norms, res queries
        add_np_f32(f"{B}.attn_q_clip.weight",   f"{S}.self_attn.q_proj.norm.scale")
        add_np_f32(f"{B}.attn_sink_proj.weight", f"{S}.self_attn.sink_proj.weight")
        add_np_f32(f"{B}.attn_rel_bias.weight", f"{S}.self_attn.relative_position_bias.proj", xform=lambda a: a.T)
        add_np_f32(f"{B}.attn_rel_clip.weight", f"{S}.self_attn.relative_position_bias.norm.scale")
        add_np_f32(f"{B}.attn_post_conv.weight", f"{S}.post_attention_convolution.conv1d.weight", xform=lambda a: a.squeeze(1))
        add_np_f32(f"{B}.ffn_post_conv.weight",  f"{S}.post_mlp_convolution.conv1d.weight", xform=lambda a: a.squeeze(1))

        if swa_pattern[i]:
            add_np_f32(f"{B}.attn_norm.weight",   f"{S}.input_layernorm.weight")
            add_np_f32(f"{B}.attn_k_conv.weight", f"{S}.self_attn.k_proj.sconv.conv1d.weight", xform=lambda a: a.squeeze(1))
            add_np_f32(f"{B}.attn_v_conv.weight", f"{S}.self_attn.v_proj.sconv.conv1d.weight", xform=lambda a: a.squeeze(1))
        else:
            add_np_f32(f"{B}.attn_q_inp_norm.weight",  f"{S}.q_input_layernorm.weight")
            add_np_f32(f"{B}.attn_k_inp_norm.weight",  f"{S}.k_input_layernorm.weight")
            add_np_f32(f"{B}.attn_v_inp_norm.weight",  f"{S}.v_input_layernorm.weight")
            add_np_f32(f"{B}.attn_k_conv.weight",      f"{S}.self_attn.k_proj.sconv.static_weight", xform=lambda a: a.T[:, ::-1])
            add_np_f32(f"{B}.attn_v_conv.weight",      f"{S}.self_attn.v_proj.sconv.static_weight", xform=lambda a: a.T[:, ::-1])
            add_np_f32(f"{B}.attn_k_conv_proj.weight", f"{S}.self_attn.k_proj.sconv.weight_proj.weight")
            add_np_f32(f"{B}.attn_v_conv_proj.weight", f"{S}.self_attn.v_proj.sconv.weight_proj.weight")

        if i > 0:
            add_np_f32(f"{B}.attn_res_query.weight", f"{S}.attention_input.query")
        add_np_f32(f"{B}.ffn_res_query.weight", f"{S}.mlp_input.query")

        # MoE router + norm + bias
        add_np_f32(f"{B}.ffn_norm.weight",     f"{S}.post_attention_layernorm.weight")
        add_np_f32(f"{B}.ffn_gate_inp.weight", f"{S}.mlp.gate.weight")
        rb = np.ascontiguousarray(router_bias_all[i], dtype=np.float32)
        w.add_tensor(f"{B}.exp_probs_b.bias", (n_expert,), GGML_TYPE_F32, rb.nbytes, lambda a=rb: a.tobytes())

        # MoE trellis payloads (untiled to server-order rows per expert!)
        meta_arr = cont.blob(f"{L}.moe.meta", (n_expert, 4))
        add_raw_i32(f"{B}.fv51_moe_meta", f"{L}.moe.meta")
        add_np_f16(f"{B}.fv51_moe_gu_al", f"{L}.moe.gu_al")
        add_np_f16(f"{B}.fv51_moe_dn_al", f"{L}.moe.dn_al")

        def untile_all_experts(layer_prefix: str, side: str, meta_m: np.ndarray):
            R = 2 * n_ff_exp if side == "gu" else n_embd
            ntr = 4 if side == "gu" else 2
            col_r, col_o = (0, 2) if side == "gu" else (1, 3)
            e_info = cont.entry(f"{layer_prefix}.moe.{side}_pay")
            out_buf = bytearray(e_info["nbytes"])
            for ex in range(n_expert):
                r = int(meta_m[ex, col_r])
                off = int(meta_m[ex, col_o])
                nb = R * ntr * 18 * r
                raw = np.frombuffer(cont.read_slice(f"{layer_prefix}.moe.{side}_pay", off, nb), dtype=np.uint8)
                srv = n2r.untile_trellis_mac(raw, R, ntr, r)
                out_buf[off:off + nb] = srv.tobytes()
            return bytes(out_buf)

        gu_nbytes = cont.entry(f"{L}.moe.gu_pay")["nbytes"]
        dn_nbytes = cont.entry(f"{L}.moe.dn_pay")["nbytes"]
        w.add_tensor(f"{B}.fv51_moe_gu_pay", (gu_nbytes,), GGML_TYPE_I8, gu_nbytes,
                     lambda lp=L, mm=meta_arr: untile_all_experts(lp, "gu", mm))
        w.add_tensor(f"{B}.fv51_moe_dn_pay", (dn_nbytes,), GGML_TYPE_I8, dn_nbytes,
                     lambda lp=L, mm=meta_arr: untile_all_experts(lp, "dn", mm))

        # Loop core message controllers (L06..L17)
        if loop_start <= i < loop_end:
            mq = np.ascontiguousarray(msg_q_all[i - loop_start], dtype=np.float32)
            w.add_tensor(f"{B}.loop_msg_query.weight", (n_embd, 4), GGML_TYPE_F32, mq.nbytes, lambda a=mq: a.tobytes())
            for ctrl_n2, ctrl_gg in (("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
                add_np_f16(f"{B}.loop_{ctrl_gg}_ctrl_down.weight",   f"{S}.{ctrl_n2}_message_gate.down_proj.weight")
                add_np_f16(f"{B}.loop_{ctrl_gg}_ctrl_gain.weight",   f"{S}.{ctrl_n2}_message_gate.message_gate_proj.weight")
                add_np_f16(f"{B}.loop_{ctrl_gg}_ctrl_forget.weight", f"{S}.{ctrl_n2}_message_gate.forget_gate_proj.weight")

    print(f"Writing {len(w.tensors)} tensors to {out_path}...", flush=True)
    total_bytes = w.write()
    cont.close()
    print(f"DONE: {out_path} ({total_bytes / 1e9:.3f} GB, {len(w.tensors)} tensors) in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("/models/hf/Neutrino-2"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    convert(args.model_dir, args.out)


if __name__ == "__main__":
    main()
