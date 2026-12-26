#!/usr/bin/env python3
"""Standalone CPU reference & parity verifier for Neutrino-2-Draft (`eagle3_v2`).

Implements:
  - Pure-NumPy FEAG3M01 and GGUF (`eagle3_v2`, `GGML_TYPE_NF4_FV51`) readers
  - Lossless dequantization of `block_nf4_fv51` (exact match to patch 0616/0620)
  - Exact `eagle3_v2` forward pass (`mix`, `append_ctx`, `step_one`)
  - `--self-test`: synthetic unit self-test (no external weights needed)
  - `--verify-gguf FEAG3_WEIGHTS DRAFT_GGUF`: proves 0.000000 lossless NF4 weight
    repack across all 27 matrices and exact metadata parity
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_neutrino2_draft_to_gguf as conv

FV51_NF4_LUT = conv.FV51_NF4_LUT


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = x.astype(np.float32)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(ms + eps)) * w.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return x32 / (1.0 + np.exp(-x32))


def rope_neox(x: np.ndarray, pos: np.ndarray, theta: float = 1e6) -> np.ndarray:
    """NeoX-style rotary embedding on x [S, H, D] with positions pos [S]."""
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float32) / float(D)))
    angles = pos.astype(np.float32)[:, None] * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1).astype(np.float32)


def dequant_nf4_fv51(raw: bytes, R: int, C: int) -> np.ndarray:
    """Dequantize contiguous block_nf4_fv51 [R, C//128, 66] -> float32 [R, C]."""
    assert C % 128 == 0
    ng = C // 128
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(R, ng, 66)
    sc = arr[:, :, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, :, 2:]
    lo = FV51_NF4_LUT[qs & 0x0F]
    hi = FV51_NF4_LUT[(qs >> 4) & 0x0F]
    out = np.empty((R, ng, 128), dtype=np.float32)
    out[:, :, 0::2] = lo
    out[:, :, 1::2] = hi
    out *= sc
    return out.reshape(R, C)


def dequant_feag3_linear(cont: conv.Feag3Container, prefix: str) -> np.ndarray:
    pay_e = cont.entries[prefix + ".pay"]
    R, C = [int(x) for x in pay_e["orig_shape"]]
    raw = conv.pack_nf4_fv51_from_feag3(cont.blob(prefix + ".pay"), cont.blob(prefix + ".sc"), R, C)
    return dequant_nf4_fv51(raw, R, C)


class GGUFReader:
    """Minimal pure-Python GGUF v3 reader for eagle3_v2 verification."""

    _SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    _FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path: Path):
        self.path = path
        self.kvs: dict[str, object] = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF"
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            assert ver in (2, 3)

            def rd(vt: int):
                if vt in self._SIZES:
                    return struct.unpack(self._FMTS[vt], f.read(self._SIZES[vt]))[0]
                if vt == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    return f.read(n).decode("utf-8", "replace")
                if vt == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if n > 1024:
                        if et in self._SIZES:
                            f.seek(self._SIZES[et] * n, 1)
                        else:
                            for _ in range(n):
                                rd(et)
                        return f"<arr[{n}]>"
                    return [rd(et) for _ in range(n)]
                raise ValueError(f"unknown GGUF value type {vt}")

            for _ in range(n_kv):
                kl = struct.unpack("<Q", f.read(8))[0]
                k = f.read(kl).decode("utf-8")
                vt = struct.unpack("<I", f.read(4))[0]
                self.kvs[k] = rd(vt)

            for _ in range(n_tensors):
                nl = struct.unpack("<Q", f.read(8))[0]
                name = f.read(nl).decode("utf-8")
                ndim = struct.unpack("<I", f.read(4))[0]
                ne = tuple(struct.unpack(f"<{ndim}Q", f.read(8 * ndim)))
                gtype, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (ne, gtype, off)

            align = int(self.kvs.get("general.alignment", 32))
            pos = f.tell()
            self.data_start = pos + ((align - (pos % align)) % align)
        self._fp = open(path, "rb")

    def close(self):
        self._fp.close()

    def tensor_f32(self, name: str) -> np.ndarray:
        ne, gtype, off = self.tensors[name]
        self._fp.seek(self.data_start + off)
        shape_np = tuple(reversed(ne))
        if gtype == conv.GGML_TYPE_F32:
            n = int(np.prod(shape_np))
            return np.frombuffer(self._fp.read(4 * n), dtype=np.float32).reshape(shape_np).copy()
        if gtype == conv.GGML_TYPE_I32:
            n = int(np.prod(shape_np))
            return np.frombuffer(self._fp.read(4 * n), dtype=np.int32).reshape(shape_np).copy()
        if gtype == conv.GGML_TYPE_I64:
            n = int(np.prod(shape_np))
            return np.frombuffer(self._fp.read(8 * n), dtype=np.int64).reshape(shape_np).copy()
        if gtype == conv.GGML_TYPE_NF4_FV51:
            R, C = shape_np
            raw = self._fp.read(R * (C // 128) * 66)
            return dequant_nf4_fv51(raw, R, C)
        raise ValueError(f"Unsupported tensor type {gtype} for {name}")


class Eagle3V2Ref:
    """Pure-NumPy EAGLE-3 v2 draft head reference loaded from an eagle3_v2 GGUF."""

    def __init__(self, gguf_path: Path):
        r = GGUFReader(gguf_path)
        try:
            self.n_embd = int(r.kvs["eagle3_v2.embedding_length"])
            self.n_layer = int(r.kvs["eagle3_v2.block_count"])
            self.n_head = int(r.kvs["eagle3_v2.attention.head_count"])
            self.n_head_kv = int(r.kvs["eagle3_v2.attention.head_count_kv"])
            self.head_dim = int(r.kvs["eagle3_v2.attention.key_length"])
            self.eps = float(r.kvs["eagle3_v2.attention.layer_norm_rms_epsilon"])
            self.rope_theta = float(r.kvs["eagle3_v2.rope.freq_base"])
            self.layer_windows = [int(x) for x in r.kvs["eagle3_v2.layer_windows"]]

            self.tap_norm = r.tensor_f32("eagle3_v2.tap_norm.weight")
            self.fuse_ch = r.tensor_f32("eagle3_v2.fuse_ch_weight.weight")
            self.step_bias = r.tensor_f32("eagle3_v2.step_bias")
            self.gate_tgt = r.tensor_f32("eagle3_v2.gate_tgt")
            self.gate_rec = r.tensor_f32("eagle3_v2.gate_rec")
            self.input_dflare_norm = r.tensor_f32("eagle3_v2.input_dflare_norm.weight")
            self.rec_norm = r.tensor_f32("eagle3_v2.rec_norm.weight")
            self.output_norm = r.tensor_f32("output_norm.weight")
            self.d2t = r.tensor_f32("d2t") if "d2t" in r.tensors else None

            self.layers = []
            for i in range(self.n_layer):
                self.layers.append({
                    "ctx_norm":   r.tensor_f32(f"blk.{i}.ctx_norm.weight"),
                    "in_norm":    r.tensor_f32(f"blk.{i}.attn_norm.weight"),
                    "post_norm":  r.tensor_f32(f"blk.{i}.ffn_norm.weight"),
                    "q_norm":     r.tensor_f32(f"blk.{i}.attn_q_norm.weight"),
                    "k_norm":     r.tensor_f32(f"blk.{i}.attn_k_norm.weight"),
                    "k_norm_ctx": r.tensor_f32(f"blk.{i}.attn_k_ctx_norm.weight"),
                    "wq":         r.tensor_f32(f"blk.{i}.attn_q.weight"),
                    "wk":         r.tensor_f32(f"blk.{i}.attn_k.weight"),
                    "wv":         r.tensor_f32(f"blk.{i}.attn_v.weight"),
                    "wk_ctx":     r.tensor_f32(f"blk.{i}.attn_k_ctx.weight"),
                    "wv_ctx":     r.tensor_f32(f"blk.{i}.attn_v_ctx.weight"),
                    "wo":         r.tensor_f32(f"blk.{i}.attn_output.weight"),
                    "wgate":      r.tensor_f32(f"blk.{i}.ffn_gate.weight"),
                    "wup":        r.tensor_f32(f"blk.{i}.ffn_up.weight"),
                    "wdown":      r.tensor_f32(f"blk.{i}.ffn_down.weight"),
                })
        finally:
            r.close()
        self.reset()

    def reset(self):
        self.ctx_k = [[] for _ in range(self.n_layer)]
        self.ctx_v = [[] for _ in range(self.n_layer)]
        self.ctx_pos = []
        self.carried_0 = None

    def mix(self, taps: np.ndarray, row: int, norm_w: np.ndarray) -> np.ndarray:
        acc = np.zeros((taps.shape[0], self.n_embd), dtype=np.float32)
        for k in range(4):
            hk = rms_norm(taps[:, k, :], self.tap_norm[k], self.eps)
            acc += hk * self.fuse_ch[row, k][None, :]
        return rms_norm(acc, norm_w, self.eps)

    def append_ctx(self, taps: np.ndarray, pos0: int) -> np.ndarray:
        S = taps.shape[0]
        pos = np.arange(pos0, pos0 + S, dtype=np.int64)
        self.ctx_pos.extend(pos.tolist())
        for i, L in enumerate(self.layers):
            xl = self.mix(taps, i, L["ctx_norm"])
            k = (xl @ L["wk_ctx"].T).reshape(S, self.n_head_kv, self.head_dim)
            v = (xl @ L["wv_ctx"].T).reshape(S, self.n_head_kv, self.head_dim)
            k = rms_norm(k, L["k_norm_ctx"], self.eps)
            k = rope_neox(k, pos, self.rope_theta)
            self.ctx_k[i].append(k)
            self.ctx_v[i].append(v)
        c0 = self.mix(taps, 3, self.input_dflare_norm) * self.gate_tgt[None, :]
        self.carried_0 = c0[-1].copy()
        return c0

    def step_one(
        self,
        tok_embd_normed: np.ndarray,
        carried: np.ndarray,
        pos: int,
        draft_k: list[list[np.ndarray]],
        draft_v: list[list[np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = (tok_embd_normed.astype(np.float32) + self.step_bias + carried.astype(np.float32))[None, :]
        pos_arr = np.array([pos], dtype=np.int64)
        scale = 1.0 / math.sqrt(self.head_dim)
        gqa = self.n_head // self.n_head_kv

        for i, L in enumerate(self.layers):
            h = rms_norm(x, L["in_norm"], self.eps)
            q = (h @ L["wq"].T).reshape(1, self.n_head, self.head_dim)
            k = (h @ L["wk"].T).reshape(1, self.n_head_kv, self.head_dim)
            v = (h @ L["wv"].T).reshape(1, self.n_head_kv, self.head_dim)
            q = rope_neox(rms_norm(q, L["q_norm"], self.eps), pos_arr, self.rope_theta)
            k = rope_neox(rms_norm(k, L["k_norm"], self.eps), pos_arr, self.rope_theta)
            draft_k[i].append(k)
            draft_v[i].append(v)

            k_all = np.concatenate(self.ctx_k[i] + draft_k[i], axis=0)
            v_all = np.concatenate(self.ctx_v[i] + draft_v[i], axis=0)
            win = self.layer_windows[i]
            if k_all.shape[0] > win:
                k_all = k_all[-win:]
                v_all = v_all[-win:]

            k_rep = np.repeat(k_all, gqa, axis=1)
            v_rep = np.repeat(v_all, gqa, axis=1)
            scores = np.einsum("hd,thd->ht", q[0], k_rep) * scale
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            attn_out = np.einsum("ht,thd->hd", probs, v_rep).reshape(1, self.n_head * self.head_dim)
            x = x + attn_out @ L["wo"].T

            h2 = rms_norm(x, L["post_norm"], self.eps)
            ffn = (silu(h2 @ L["wgate"].T) * (h2 @ L["wup"].T)) @ L["wdown"].T
            x = x + ffn

        a_prev = x[0].copy()
        out_normed = rms_norm(a_prev, self.output_norm, self.eps)
        carried_next = rms_norm(a_prev, self.rec_norm, self.eps) * self.gate_rec
        return out_normed, a_prev, carried_next


def verify_gguf_lossless(feag3_path: Path, gguf_path: Path) -> None:
    cont = conv.Feag3Container(feag3_path)
    r = GGUFReader(gguf_path)
    try:
        worst = 0.0
        n_mat = 0
        for i in range(3):
            for gg_name, src_name in [
                (f"blk.{i}.attn_q.weight",      f"E{i}.attn.q_proj"),
                (f"blk.{i}.attn_k.weight",      f"E{i}.attn.k_proj"),
                (f"blk.{i}.attn_v.weight",      f"E{i}.attn.v_proj"),
                (f"blk.{i}.attn_k_ctx.weight",  f"E{i}.attn.k_proj_ctx"),
                (f"blk.{i}.attn_v_ctx.weight",  f"E{i}.attn.v_proj_ctx"),
                (f"blk.{i}.attn_output.weight", f"E{i}.attn.o_proj"),
                (f"blk.{i}.ffn_gate.weight",    f"E{i}.mlp.gate_proj"),
                (f"blk.{i}.ffn_up.weight",      f"E{i}.mlp.up_proj"),
                (f"blk.{i}.ffn_down.weight",    f"E{i}.mlp.down_proj"),
            ]:
                a = dequant_feag3_linear(cont, src_name)
                b = r.tensor_f32(gg_name)
                err = float(np.max(np.abs(a - b)))
                worst = max(worst, err)
                n_mat += 1
                assert err == 0.0, f"{gg_name} mismatch: {err}"
        assert r.kvs["general.architecture"] == "eagle3_v2"
        assert r.kvs["eagle3_v2.target_layers"] == [17, 29, 41, 48]
        assert r.kvs["eagle3_v2.layer_windows"] == [1024, 8192, 1024]
        print(f"PASS lossless FEAG3M01 -> GGUF parity ({n_mat} NF4_FV51 matrices): worst_max_abs_diff={worst:.8f}")
    finally:
        cont.close()
        r.close()


def self_test() -> None:
    rng = np.random.default_rng(7)
    R, C = 64, 256
    ng = C // 128
    pay = rng.integers(0, 256, size=(R // 32, C // 32, 32, 16), dtype=np.uint8)
    sc = rng.uniform(0.01, 0.5, size=(R // 32, ng, 32)).astype(np.float16)
    packed = conv.pack_nf4_fv51_from_feag3(pay.ravel(), sc.ravel(), R, C)
    W = dequant_nf4_fv51(packed, R, C)
    pay_rm = pay.transpose(0, 2, 1, 3).reshape(R, C // 2)
    sc_rm = sc.transpose(0, 2, 1).reshape(R, ng).astype(np.float32)
    W_ref = np.empty((R, C), dtype=np.float32)
    for r in range(R):
        for g in range(ng):
            for j in range(64):
                b = int(pay_rm[r, g * 64 + j])
                W_ref[r, g * 128 + 2 * j] = FV51_NF4_LUT[b & 0xF] * sc_rm[r, g]
                W_ref[r, g * 128 + 2 * j + 1] = FV51_NF4_LUT[(b >> 4) & 0xF] * sc_rm[r, g]
    assert np.array_equal(W, W_ref), f"NF4 untile mismatch: {np.max(np.abs(W - W_ref))}"
    x = rng.standard_normal((4, 8, 128)).astype(np.float32)
    y = rope_neox(x, np.array([0, 1, 100, 32767]))
    assert np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1), atol=1e-5)
    print("PASS neutrino2_draft_ref --self-test (NF4_FV51 untile + RoPE norm)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Neutrino-2 EAGLE-3 v2 draft head reference & verifier")
    ap.add_argument("--self-test", action="store_true", help="Run standalone synthetic self-test")
    ap.add_argument("--verify-gguf", nargs=2, metavar=("FEAG3", "GGUF"), help="Verify lossless FEAG3M01 -> GGUF parity")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
    if args.verify_gguf:
        verify_gguf_lossless(Path(args.verify_gguf[0]), Path(args.verify_gguf[1]))
    if not args.self_test and not args.verify_gguf:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
