#!/usr/bin/env python3
"""Lossless converter from Fermion-Research Neutrino-2-Draft FEAG3M01 weights
(`neutrino-2-draft-mac-v4.weights` or `neutrino-2-draft-mac.weights`)
to a ~136 MB lossless GGUF (`general.architecture = eagle3_v2`) using native
`GGML_TYPE_NF4_FV51` (enum 44, g=128, 66 B/block) for all 27 draft projection
matrices.

Zero re-quantization loss: the FEAG3M01 NF4 centroids are bit-identical to
`fv51_nf4_lut` (patch 0616/0620), and `v51_nf4_g128_u4_tg` untiles directly
into contiguous `block_nf4_fv51` blocks.

Pure Python stdlib + NumPy (no torch, no gguf package required).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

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
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32      = 0
GGML_TYPE_F16      = 1
GGML_TYPE_I32      = 26
GGML_TYPE_I64      = 27
GGML_TYPE_NF4_FV51 = 44  # 128 weights = f16 d (2B) + qs[64] (66B)

# Exact fv51_nf4_lut from llama.cpp patch 0616 / 0620
FV51_NF4_LUT = np.array([
    -2.7325894832611084, -2.069017171859741,  -1.6180464029312134, -1.2562311887741089,
    -0.9423404932022095, -0.6567590832710266, -0.38804829120635986, -0.12839500606060028,
     0.12839500606060028, 0.38804829120635986, 0.6567590832710266,  0.9423404932022095,
     1.2562311887741089,  1.6180464029312134,  2.069017171859741,   2.7325894832611084,
], dtype=np.float32)


def untile_4bit_pay(pay_flat: np.ndarray, R: int, C: int, tg: int = 32) -> np.ndarray:
    """Untile v51_nf4_g128_u4_tg payload [R//32, C//32, 32, 16] -> row-major [R, C//2]."""
    assert R % tg == 0 and C % 32 == 0
    return np.ascontiguousarray(
        pay_flat.reshape(R // tg, C // 32, tg, 16).transpose(0, 2, 1, 3).reshape(R, C // 2),
        dtype=np.uint8,
    )


def untile_sc(sc_flat: np.ndarray, R: int, ng: int, tg: int = 32) -> np.ndarray:
    """Untile v51_nf4_g128_sc [R//32, ng, 32] -> row-major [R, ng] float16."""
    assert R % tg == 0
    return np.ascontiguousarray(
        sc_flat.reshape(R // tg, ng, tg).transpose(0, 2, 1).reshape(R, ng),
        dtype=np.float16,
    )


def pack_nf4_fv51_from_feag3(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> bytes:
    """Losslessly repack FEAG3M01 tiled NF4_g128 (tg=32) into contiguous block_nf4_fv51."""
    assert C % 128 == 0 and R % 32 == 0
    ng = C // 128
    pay = untile_4bit_pay(pay_flat, R, C, tg=32).reshape(R, ng, 64)
    sc = untile_sc(sc_flat, R, ng, tg=32).view(np.uint8).reshape(R, ng, 2)
    out = np.empty((R, ng, 66), dtype=np.uint8)
    out[:, :, :2] = sc
    out[:, :, 2:] = pay
    return out.tobytes()


class Feag3Container:
    """Read-only accessor for FEAG3M01 weight files."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            self.magic = f.read(8)
            if self.magic != b"FEAG3M01":
                raise ValueError(f"{path}: expected FEAG3M01 magic, got {self.magic!r}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            if hlen > 64 * 1024 * 1024:
                raise ValueError(f"{path}: implausible header length {hlen}")
            self.header = json.loads(f.read(hlen).decode("utf-8"))
        self.entries = {e["name"]: e for e in self.header["entries"]}
        self._fp = open(path, "rb")

    def close(self):
        self._fp.close()

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def blob(self, name: str) -> np.ndarray:
        e = self.entries[name]
        self._fp.seek(e["offset"])
        raw = self._fp.read(e["nbytes"])
        if len(raw) != e["nbytes"]:
            raise EOFError(f"{self.path}: truncated read for {name}")
        return np.frombuffer(raw, dtype=np.dtype(e["dtype"])).reshape(e["shape"]).copy()


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class GGUFWriter:
    """Minimal pure-Python GGUF v3 writer (32-byte aligned)."""

    def __init__(self, path: Path):
        self.path = path
        self.kvs: list[tuple[str, int, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, int, object]] = []

    def add_raw_kv(self, k: str, vtype: int, payload: bytes):
        self.kvs.append((k, vtype, payload))

    def add_u32(self, k: str, v: int):
        self.kvs.append((k, GGUF_TYPE_UINT32, struct.pack("<I", int(v))))

    def add_i32(self, k: str, v: int):
        self.kvs.append((k, GGUF_TYPE_INT32, struct.pack("<i", int(v))))

    def add_f32(self, k: str, v: float):
        self.kvs.append((k, GGUF_TYPE_FLOAT32, struct.pack("<f", float(v))))

    def add_bool(self, k: str, v: bool):
        self.kvs.append((k, GGUF_TYPE_BOOL, struct.pack("<B", 1 if v else 0)))

    def add_str(self, k: str, v: str):
        self.kvs.append((k, GGUF_TYPE_STRING, _pack_str(v)))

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
            parts.append(_pack_str(s))
        self.kvs.append((k, GGUF_TYPE_ARRAY, b"".join(parts)))

    def add_tensor(self, name: str, ne: tuple[int, ...], ggml_type: int, nbytes: int, writer_fn):
        self.tensors.append((name, ne, ggml_type, nbytes, writer_fn))

    def write(self):
        offsets = []
        cur = 0
        for _, _, _, nbytes, _ in self.tensors:
            if cur % GGUF_DEFAULT_ALIGNMENT != 0:
                cur += GGUF_DEFAULT_ALIGNMENT - (cur % GGUF_DEFAULT_ALIGNMENT)
            offsets.append(cur)
            cur += nbytes

        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs)))
            for k, vtype, payload in self.kvs:
                f.write(_pack_str(k))
                f.write(struct.pack("<I", vtype))
                f.write(payload)
            for (name, ne, ggml_type, _, _), off in zip(self.tensors, offsets):
                f.write(_pack_str(name))
                f.write(struct.pack("<I", len(ne)))
                for d in ne:
                    f.write(struct.pack("<Q", int(d)))
                f.write(struct.pack("<IQ", ggml_type, off))

            pos = f.tell()
            pad = (GGUF_DEFAULT_ALIGNMENT - (pos % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)
            data_start = f.tell()

            for (name, _, _, nbytes, writer_fn), off in zip(self.tensors, offsets):
                want = data_start + off
                cur_pos = f.tell()
                if cur_pos < want:
                    f.write(b"\x00" * (want - cur_pos))
                raw = writer_fn()
                if len(raw) != nbytes:
                    raise RuntimeError(f"Tensor {name}: wrote {len(raw)} bytes, expected {nbytes}")
                f.write(raw)
        os.replace(tmp, self.path)


_SCALAR_SIZES = {
    GGUF_TYPE_UINT8: 1, GGUF_TYPE_INT8: 1, GGUF_TYPE_UINT16: 2, GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4, GGUF_TYPE_INT32: 4, GGUF_TYPE_FLOAT32: 4, GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8, GGUF_TYPE_INT64: 8, GGUF_TYPE_FLOAT64: 8,
}


def read_gguf_tokenizer_kvs(gguf_path: Path) -> list[tuple[str, int, bytes]]:
    """Copy raw `tokenizer.*` KV payloads from an existing target GGUF without external deps."""
    out: list[tuple[str, int, bytes]] = []
    with open(gguf_path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"{gguf_path}: not a GGUF file")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2 or ver > 3:
            raise ValueError(f"{gguf_path}: unsupported GGUF version {ver}")

        def read_val(vt: int) -> bytes:
            if vt in _SCALAR_SIZES:
                return f.read(_SCALAR_SIZES[vt])
            if vt == GGUF_TYPE_STRING:
                slen = struct.unpack("<Q", f.read(8))[0]
                return struct.pack("<Q", slen) + f.read(slen)
            if vt == GGUF_TYPE_ARRAY:
                hdr = f.read(12)
                elem_t, n = struct.unpack("<IQ", hdr)
                if elem_t in _SCALAR_SIZES:
                    return hdr + f.read(_SCALAR_SIZES[elem_t] * n)
                parts = [hdr]
                for _ in range(n):
                    parts.append(read_val(elem_t))
                return b"".join(parts)
            raise ValueError(f"{gguf_path}: unknown GGUF value type {vt}")

        for _ in range(n_kv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8")
            vt = struct.unpack("<I", f.read(4))[0]
            payload = read_val(vt)
            if key.startswith("tokenizer."):
                out.append((key, vt, payload))
    return out


def load_tokenizer_from_dir(model_dir: Path):
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    max_id = max(max(vocab.values()), max((t["id"] for t in added), default=0))
    n_vocab = max_id + 1
    tokens = [""] * n_vocab
    token_types = [1] * n_vocab
    for tok, tid in vocab.items():
        tokens[tid] = tok
    for t in added:
        tid = t["id"]
        tokens[tid] = t["content"]
        token_types[tid] = 3 if t.get("special", False) else 4
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in tj["model"]["merges"]]
    tpl_path = model_dir / "chat_template.jinja"
    chat_tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.exists() else ""
    return tokens, token_types, merges, chat_tpl


def convert(
    weights_path: Path,
    out_path: Path,
    *,
    target_gguf: Path | None = None,
    tokenizer_dir: Path | None = None,
    full_vocab: bool = False,
):
    t0 = time.time()
    cont = Feag3Container(weights_path)
    try:
        cfg = cont.header["config"]
        if cfg.get("family") != "eagle3_v2":
            raise ValueError(f"Expected family 'eagle3_v2', got {cfg.get('family')!r}")
        if cfg.get("nf4_layout") != "v51_nf4_g128_u4_tg" or int(cfg.get("nf4_gsize", 0)) != 128:
            raise ValueError(f"Unsupported NF4 layout: {cfg.get('nf4_layout')!r} g={cfg.get('nf4_gsize')}")

        centroids = cont.blob("nf4_centroids").astype(np.float32)
        if not np.array_equal(centroids, FV51_NF4_LUT):
            max_diff = float(np.max(np.abs(centroids - FV51_NF4_LUT)))
            raise ValueError(f"NF4 centroids diverge from FV51_NF4_LUT (max_diff={max_diff})")

        n_embd = int(cfg["hidden_size"])
        n_layer = int(cfg["num_hidden_layers"])
        n_ff = int(cfg["intermediate_size"])
        n_head = int(cfg["num_attention_heads"])
        n_head_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        n_vocab = int(cfg["vocab_size"])
        rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        rope_theta = float(cfg.get("rope_theta", 1e6))
        softcap = float(cfg.get("final_logit_softcapping", 30.0))
        layer_windows = [int(x) for x in cfg["layer_windows"]]
        target_layer_ids = [int(x) for x in cfg["target_layer_ids"]]
        tap_capture_mode = str(cfg.get("tap_capture_mode", "core_exit_post_l17_plus_final_norm"))
        n_taps = len(target_layer_ids)

        if len(layer_windows) != n_layer:
            raise ValueError(f"layer_windows len {len(layer_windows)} != n_layer {n_layer}")
        min_win = min(layer_windows)
        swa_pattern = [w == min_win for w in layer_windows]

        w = GGUFWriter(out_path)
        w.add_str("general.architecture", "eagle3_v2")
        w.add_str("general.type", "model")
        w.add_str("general.name", weights_path.stem)
        w.add_u32("general.quantization_version", 2)

        P = "eagle3_v2."
        w.add_u32(P + "context_length", 32768)
        w.add_u32(P + "embedding_length", n_embd)
        w.add_u32(P + "block_count", n_layer)
        w.add_u32(P + "feed_forward_length", n_ff)
        w.add_u32(P + "attention.head_count", n_head)
        w.add_u32(P + "attention.head_count_kv", n_head_kv)
        w.add_u32(P + "attention.key_length", head_dim)
        w.add_u32(P + "attention.value_length", head_dim)
        w.add_f32(P + "attention.layer_norm_rms_epsilon", rms_eps)
        w.add_u32(P + "rope.dimension_count", head_dim)
        w.add_f32(P + "rope.freq_base", rope_theta)
        w.add_f32(P + "final_logit_softcapping", softcap)
        w.add_u32(P + "attention.sliding_window", min_win)
        w.add_arr_bool(P + "attention.sliding_window_pattern", swa_pattern)
        w.add_arr_u32(P + "layer_windows", layer_windows)
        w.add_arr_i32(P + "target_layers", target_layer_ids)
        w.add_u32(P + "target_hidden_size", n_embd)
        w.add_u32(P + "vocab_size", n_vocab)
        w.add_str(P + "tap_capture_mode", tap_capture_mode)
        w.add_u32(P + "max_draft_context", 32768)

        if target_gguf is not None:
            tok_kvs = read_gguf_tokenizer_kvs(target_gguf)
            if not tok_kvs:
                raise ValueError(f"{target_gguf}: contains no tokenizer.* metadata")
            for k, vt, payload in tok_kvs:
                w.add_raw_kv(k, vt, payload)
        elif tokenizer_dir is not None:
            tokens, token_types, merges, chat_tpl = load_tokenizer_from_dir(tokenizer_dir)
            if len(tokens) != n_vocab:
                raise ValueError(f"Tokenizer vocab {len(tokens)} != draft vocab_size {n_vocab}")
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
            if chat_tpl:
                w.add_str("tokenizer.chat_template", chat_tpl)
        else:
            raise ValueError("Specify either --target-gguf or --tokenizer-dir for tokenizer metadata")

        def add_f32_arr(name: str, arr: np.ndarray):
            a = np.ascontiguousarray(arr, dtype=np.float32)
            ne = tuple(reversed(a.shape))
            w.add_tensor(name, ne, GGML_TYPE_F32, a.nbytes, lambda x=a: x.tobytes())

        def add_i64_arr(name: str, arr: np.ndarray):
            a = np.ascontiguousarray(arr, dtype=np.int64)
            ne = tuple(reversed(a.shape))
            w.add_tensor(name, ne, GGML_TYPE_I64, a.nbytes, lambda x=a: x.tobytes())

        def add_nf4_pair(gguf_name: str, src_prefix: str):
            pay_e = cont.entries[src_prefix + ".pay"]
            R, C = [int(x) for x in pay_e["orig_shape"]]
            ng = C // 128
            nbytes = R * ng * 66
            def _pack(p=src_prefix, r=R, c=C):
                return pack_nf4_fv51_from_feag3(cont.blob(p + ".pay"), cont.blob(p + ".sc"), r, c)
            w.add_tensor(gguf_name, (C, R), GGML_TYPE_NF4_FV51, nbytes, _pack)

        tap_norms = np.stack([cont.blob(f"tap_norm.{k}").astype(np.float32) for k in range(n_taps)], axis=0)
        add_f32_arr("eagle3_v2.tap_norm.weight", tap_norms)
        add_f32_arr("eagle3_v2.fuse_ch_weight.weight", cont.blob("fuse_ch_weight"))
        add_f32_arr("eagle3_v2.step_bias", cont.blob("step_bias"))
        add_f32_arr("eagle3_v2.gate_tgt", cont.blob("gate_tgt"))
        add_f32_arr("eagle3_v2.gate_rec", cont.blob("gate_rec"))
        add_f32_arr("eagle3_v2.input_dflare_norm.weight", cont.blob("input_dflare_norm"))
        add_f32_arr("eagle3_v2.rec_norm.weight", cont.blob("rec_norm"))
        add_f32_arr("output_norm.weight", cont.blob("norm.weight"))

        if "conf.w0" in cont:
            add_f32_arr("eagle3_v2.conf_w0.weight", cont.blob("conf.w0"))
            add_f32_arr("eagle3_v2.conf_w0.bias", cont.blob("conf.b0"))
            add_f32_arr("eagle3_v2.conf_w2.weight", cont.blob("conf.w2"))
            add_f32_arr("eagle3_v2.conf_w2.bias", cont.blob("conf.b2"))

        if not full_vocab and "vocab_ids" in cont:
            add_i64_arr("d2t", cont.blob("vocab_ids"))

        for i in range(n_layer):
            p = f"E{i}"
            add_f32_arr(f"blk.{i}.ctx_norm.weight",        cont.blob(f"{p}.dflare_norm"))
            add_f32_arr(f"blk.{i}.attn_norm.weight",       cont.blob(f"{p}.in_norm"))
            add_f32_arr(f"blk.{i}.ffn_norm.weight",        cont.blob(f"{p}.post_norm"))
            add_f32_arr(f"blk.{i}.attn_q_norm.weight",     cont.blob(f"{p}.q_norm"))
            add_f32_arr(f"blk.{i}.attn_k_norm.weight",     cont.blob(f"{p}.k_norm"))
            add_f32_arr(f"blk.{i}.attn_k_ctx_norm.weight", cont.blob(f"{p}.k_norm_ctx"))

            add_nf4_pair(f"blk.{i}.attn_q.weight",         f"{p}.attn.q_proj")
            add_nf4_pair(f"blk.{i}.attn_k.weight",         f"{p}.attn.k_proj")
            add_nf4_pair(f"blk.{i}.attn_v.weight",         f"{p}.attn.v_proj")
            add_nf4_pair(f"blk.{i}.attn_k_ctx.weight",     f"{p}.attn.k_proj_ctx")
            add_nf4_pair(f"blk.{i}.attn_v_ctx.weight",     f"{p}.attn.v_proj_ctx")
            add_nf4_pair(f"blk.{i}.attn_output.weight",    f"{p}.attn.o_proj")
            add_nf4_pair(f"blk.{i}.ffn_gate.weight",       f"{p}.mlp.gate_proj")
            add_nf4_pair(f"blk.{i}.ffn_up.weight",         f"{p}.mlp.up_proj")
            add_nf4_pair(f"blk.{i}.ffn_down.weight",       f"{p}.mlp.down_proj")

        w.write()
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(
            f"Wrote {out_path} ({sz_mb:.2f} MiB, {len(w.tensors)} tensors, "
            f"d2t={'off' if full_vocab else 'on'}) in {time.time() - t0:.2f}s"
        )
    finally:
        cont.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Neutrino-2-Draft FEAG3M01 weights to lossless NF4_FV51 GGUF")
    ap.add_argument("weights", type=Path, help="Path to neutrino-2-draft-mac[-v4].weights (FEAG3M01)")
    ap.add_argument("-o", "--outfile", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--target-gguf", type=Path, default=None, help="Copy tokenizer.* metadata from this target GGUF")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Load tokenizer.json (+ chat_template.jinja) from this dir")
    ap.add_argument("--full-vocab", action="store_true", help="Omit d2t sub-vocab table (full target vocab drafting)")
    args = ap.parse_args(argv)
    convert(
        args.weights,
        args.outfile,
        target_gguf=args.target_gguf,
        tokenizer_dir=args.tokenizer_dir,
        full_vocab=args.full_vocab,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
