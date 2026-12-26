#!/usr/bin/env python3
"""Complete CPU-only reference decoder & verifier for Fermion-Research Neutrino-2
containers: FV51MAC1 (mac model), FEAG3M01 (mac EAGLE-3 draft), and header probes
for FERMV510 / FERMSPC1.

Pure Python + NumPy, CPU-only, read-only, zero GPU / zero fermion_research dependency.
Implements every tensor family documented in docs/neutrino2-fv51-spec.md:
  - R51 input rotations (sg, Q, normalized Sylvester Hadamard H)
  - mix16_bijective (Wellons lowbias16) & expand_hyb_l16_table (65536x4, sigma=36.0)
  - Tail-biting trellis unpack (rates r = 4, 5, 6, 7, 8) & FV51MAC1 TG=32 stream untiler
  - Attention 4-bit (g=128), L06..L17 5-bit k/v split-plane 4+1 (g=64), and L06..L17
    rank-32 f16 EoRA (plain space, scale 1.0)
  - 4-tier embeddings (q4, q3, rate-7 trellis tail, dense f32 t0_w)
  - 4-tier LM head (TG=32 t1 4-bit, t2 split-plane 2+1 3-bit, t3 rate-8 trellis, f16 t0_w)
  - EAGLE-3 draft NF4 v51_nf4_g128_u4_tg (all 27 quantized + 33 dense tensors)

Usage:
    python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2/neutrino-2-mac.weights --self-test
    python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2/neutrino-2-mac.weights \
        --ref-refs-dir /tmp/n2work/refs --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

NF3 = np.asarray(
    [-2.1519456, -1.3439093, -0.7560053, -0.2450942,
      0.2450942,  0.7560053,  1.3439093,  2.1519456],
    dtype=np.float64,
)
NF4 = np.asarray(
    [-2.7325894832611084, -2.069017171859741,  -1.6180464029312134, -1.2562311887741089,
     -0.9423404932022095, -0.6567590832710266, -0.38804829120635986, -0.12839500606060028,
      0.12839500606060028, 0.38804829120635986, 0.6567590832710266,   0.9423404932022095,
      1.2562311887741089,  1.6180464029312134,  2.069017171859741,    2.7325894832611084],
    dtype=np.float64,
)
NF5 = np.asarray(
    [-3.2617583, -2.692283,  -2.3189867, -2.0300245, -1.7885486, -1.5775354, -1.3876137, -1.2130193,
     -1.0499164, -0.8955948, -0.7480425, -0.6057003, -0.4673115, -0.331824,  -0.1983227, -0.0659805,
      0.0659805,  0.1983227,  0.331824,   0.4673115,  0.6057003,  0.7480425,  0.8955948,  1.0499164,
      1.2130193,  1.3876137,  1.5775354,  1.7885486,  2.0300245,  2.3189867,  2.692283,   3.2617583],
    dtype=np.float64,
)
NF_TABLES = {3: NF3, 4: NF4, 5: NF5}

DTYPES = {
    '<f4': ('f4', 4), '<f2': ('f2', 2), '|u1': ('u1', 1),
    '<u4': ('u4', 4), '|i1': ('i1', 1), '<i4': ('i4', 4),
}

TRELLIS_STREAMS = {
    4: (8,),
    5: (8, 2),
    6: (8, 4),
    7: (8, 4, 2),
    8: (16,),
}

_SYLV_CACHE: dict[int, np.ndarray] = {}


def sylvester(order: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix of power-of-two order (H @ H.T = I)."""
    n = 1
    while n < order:
        n <<= 1
    if n not in _SYLV_CACHE:
        H = np.array([[1.0]], dtype=np.float64)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        _SYLV_CACHE[n] = H / math.sqrt(n)
    return _SYLV_CACHE[n]


def rot_inv(x: np.ndarray, sg: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Inverse R51 rotation along the last axis (works on 1D or 2D arrays)."""
    arr = np.asarray(x, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    sg = np.asarray(sg, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    nb = Q.shape[0]
    hsz = arr.shape[1] // nb
    assert arr.shape[1] == sg.size and Q.shape == (nb, nb) and nb * hsz == arr.shape[1]
    H = sylvester(hsz)
    M = arr.reshape(arr.shape[0], nb, hsz)
    out = np.einsum('ij,rjk,lk->ril', Q.T, M, H.T).reshape(arr.shape[0], -1) * sg[None, :]
    return out[0] if was_1d else out


def rot_fwd(x: np.ndarray, sg: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Forward R51 rotation along the last axis (works on 1D or 2D arrays)."""
    arr = np.asarray(x, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    sg = np.asarray(sg, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    nb = Q.shape[0]
    hsz = arr.shape[1] // nb
    H = sylvester(hsz)
    M = (arr * sg[None, :]).reshape(arr.shape[0], nb, hsz)
    out = np.einsum('ij,rjk,kl->ril', Q, M, H).reshape(arr.shape[0], -1)
    return out[0] if was_1d else out


def mix16_bijective(x: np.ndarray) -> np.ndarray:
    """Exact 16-bit bijective mixer (Chris Wellons lowbias16; 65536/65536 exact)."""
    u = np.asarray(x, dtype=np.uint32) & 0xFFFF
    u = ((u ^ (u >> 8)) * np.uint32(0x88B5)) & 0xFFFF
    u = ((u ^ (u >> 7)) * np.uint32(0xDB2D)) & 0xFFFF
    u = (u ^ (u >> 9)) & 0xFFFF
    return u


def expand_hyb_l16_table(lut_i8: np.ndarray, sigma: float = 36.0) -> np.ndarray:
    """Expand [1024, 4] int8 LUT into the full [65536, 4] float64 trellis codebook."""
    lut = np.asarray(lut_i8, dtype=np.float64)
    assert lut.shape == (1024, 4)
    base = lut / float(sigma)
    m = mix16_bijective(np.arange(65536, dtype=np.uint32))
    lut_row = m & 1023
    signs = (m >> 10) & 0xF
    rot = (m >> 14) & 0x3
    cb = np.empty((65536, 4), dtype=np.float64)
    for k in range(4):
        src = (k + rot) & 3
        sgn = np.where((signs >> k) & 1, -1.0, 1.0)
        cb[:, k] = base[lut_row, src] * sgn
    return cb


def unpack_nbits(buf: np.ndarray | bytes, n: int, bits: int) -> np.ndarray:
    """LSB-first packed bitstream of n fixed-width codes (n % 8 == 0)."""
    b = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray, memoryview)) else np.asarray(buf, dtype=np.uint8).ravel()
    assert n % 8 == 0 and b.size >= (n * bits) // 8
    if bits == 4:
        out = np.empty(n, dtype=np.int32)
        out[0::2] = b[:n // 2] & 0xF
        out[1::2] = b[:n // 2] >> 4
        return out
    mask = (1 << bits) - 1
    out = np.empty(n, dtype=np.int32)
    acc = 0
    nacc = 0
    pos = 0
    for i in range(n):
        while nacc < bits:
            acc |= int(b[pos]) << nacc
            pos += 1
            nacc += 8
        out[i] = acc & mask
        acc >>= bits
        nacc -= bits
    return out


def unpack_trellis_tb(packed: np.ndarray, r: int, T: int = 144, L: int = 16) -> np.ndarray:
    """Exact tail-biting trellis unpack for rates r in {4, 5, 6, 7, 8}.

    packed: (N, T * r // 8) uint8 in server big-endian bitstream order.
    Returns (N, T) int32 indices in [0, 2^L - 1].
    """
    arr = np.asarray(packed, dtype=np.uint8)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    N = arr.shape[0]
    assert arr.shape[1] == (T * r) // 8
    bits = np.unpackbits(arr, axis=1, bitorder='big').reshape(N, T, r)
    weights = (1 << np.arange(r - 1, -1, -1, dtype=np.int32))
    syms = (bits * weights).sum(axis=2, dtype=np.int32)
    mask = (1 << L) - 1
    out = np.zeros((N, T), dtype=np.int32)
    k = 0
    while k * r < L:
        out |= np.roll(syms, shift=k, axis=1) << (k * r)
        k += 1
    out &= mask
    return out[0] if was_1d else out


def untile_trellis_mac(mp: np.ndarray, R: int, ntr: int, r: int) -> np.ndarray:
    """Untile FV51MAC1 TG=32 Metal-SIMD trellis payload to server-order (R, ntr, 18*r) uint8."""
    assert R % 32 == 0 and r in TRELLIS_STREAMS
    streams = TRELLIS_STREAMS[r]
    blks = np.asarray(mp, dtype=np.uint8).reshape(R // 32, ntr, 9, 32 * 2 * r)
    parts = []
    pos = 0
    for w in streams:
        seg = blks[:, :, :, pos:pos + 32 * w].reshape(R // 32, ntr, 9, 32, w)
        pos += 32 * w
        if w >= 4:
            seg = seg.reshape(R // 32, ntr, 9, 32, w // 4, 4)[..., ::-1].reshape(R // 32, ntr, 9, 32, w)
        else:
            seg = seg[..., ::-1]
        parts.append(seg)
    return np.concatenate(parts, axis=-1).transpose(0, 3, 1, 2, 4).reshape(R, ntr, 18 * r)


def untile_sc(sc_flat: np.ndarray, R: int, ng: int, tg: int = 32) -> np.ndarray:
    """Untile FV51MAC1 / FEAG3M01 TG=32 scale array to (R, ng)."""
    return np.asarray(sc_flat, dtype=np.float64).reshape(R // tg, ng, tg).transpose(0, 2, 1).reshape(R, ng)


def untile_4bit_pay(pay_flat: np.ndarray, R: int, C: int, tg: int = 32) -> np.ndarray:
    """Untile FV51MAC1 / FEAG3M01 4-bit u4_tg payload to row-major (R, C // 2) uint8."""
    return (
        np.asarray(pay_flat, dtype=np.uint8)
        .reshape(R // tg, C // 32, tg, 16)
        .transpose(0, 2, 1, 3)
        .reshape(R, C // 2)
    )


def decode_4bit_mac_rot(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int, gsize: int = 128) -> np.ndarray:
    """Decode TG=32 4-bit NF4 matrix (still in rotated space if applicable)."""
    pay = untile_4bit_pay(pay_flat, R, C)
    sc = untile_sc(sc_flat, R, C // gsize)
    codes = np.empty((R, C), dtype=np.int32)
    codes[:, 0::2] = pay & 0xF
    codes[:, 1::2] = pay >> 4
    return NF4[codes] * np.repeat(sc, gsize, axis=1)


def decode_5bit_mac_rot(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> np.ndarray:
    """Decode FV51MAC1 L06..L17 5-bit split-plane 4+1 (gsize=64) matrix in rotated space."""
    blks = np.asarray(pay_flat, dtype=np.uint8).reshape(R // 32, C // 64, 1280)
    lo0 = blks[:, :, :512].reshape(R // 32, C // 64, 32, 16)
    lo1 = blks[:, :, 512:1024].reshape(R // 32, C // 64, 32, 16)
    lo_bytes = np.concatenate([lo0, lo1], axis=3)
    lo_codes = np.empty((R // 32, C // 64, 32, 64), dtype=np.int32)
    lo_codes[..., 0::2] = lo_bytes & 0xF
    lo_codes[..., 1::2] = lo_bytes >> 4
    hi_bits = np.unpackbits(blks[:, :, 1024:].reshape(R // 32, C // 64, 32, 8), axis=-1, bitorder='little')
    codes = (lo_codes | (hi_bits.astype(np.int32) << 4)).transpose(0, 2, 1, 3).reshape(R, C)
    sc = untile_sc(sc_flat, R, C // 64)
    return NF5[codes] * np.repeat(sc, 64, axis=1)


def decode_3bit_mac_rot(pay_flat: np.ndarray, sc_flat: np.ndarray, R: int, C: int) -> np.ndarray:
    """Decode FV51MAC1 head.t2 3-bit split-plane 2+1 (gsize=128) matrix in rotated space."""
    blks = np.asarray(pay_flat, dtype=np.uint8).reshape(R // 32, C // 128, 1536)
    lo_a = blks[:, :, :512].reshape(R // 32, C // 128, 32, 16)
    lo_b = blks[:, :, 512:1024].reshape(R // 32, C // 128, 32, 16)
    lo_bytes = np.concatenate([lo_a, lo_b], axis=3)
    lo2 = np.empty((R // 32, C // 128, 32, 128), dtype=np.int32)
    lo2[..., 0::4] = lo_bytes & 3
    lo2[..., 1::4] = (lo_bytes >> 2) & 3
    lo2[..., 2::4] = (lo_bytes >> 4) & 3
    lo2[..., 3::4] = (lo_bytes >> 6) & 3
    hi1 = np.unpackbits(blks[:, :, 1024:].reshape(R // 32, C // 128, 32, 16), axis=-1, bitorder='little')
    codes = (lo2 | (hi1.astype(np.int32) << 2)).transpose(0, 2, 1, 3).reshape(R, C)
    sc = untile_sc(sc_flat, R, C // 128)
    return NF3[codes] * np.repeat(sc, 128, axis=1)


class Container:
    """FV51MAC1 / FEAG3M01 cleartext JSON container reader (and FERMV510/FERMSPC1 probe)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.f = open(self.path, 'rb')
        self.magic = self.f.read(8)
        if self.magic in (b'FV51MAC1', b'FEAG3M01'):
            self.hlen = struct.unpack('<Q', self.f.read(8))[0]
            self.header = json.loads(self.f.read(self.hlen))
            self.data0 = 16 + self.hlen
            self.entries = {e['name']: e for e in self.header['entries']}
            self.is_json = True
        else:
            self.f.seek(8)
            self.hlen = struct.unpack('<I', self.f.read(4))[0]
            self.header = None
            self.data0 = 12 + self.hlen
            self.entries = {}
            self.is_json = False
        self.size = self.path.stat().st_size

    def close(self) -> None:
        self.f.close()

    def entry(self, name: str) -> dict:
        return self.entries[name]

    def read(self, name: str) -> bytes:
        e = self.entries[name]
        self.f.seek(e['offset'])
        return self.f.read(e['nbytes'])

    def read_slice(self, name: str, byte_off: int, nbytes: int) -> bytes:
        e = self.entries[name]
        assert 0 <= byte_off and byte_off + nbytes <= e['nbytes']
        self.f.seek(e['offset'] + byte_off)
        return self.f.read(nbytes)

    def blob(self, name: str, shape=None) -> np.ndarray:
        e = self.entries[name]
        _, size = DTYPES[e['dtype']]
        raw = self.read(name)
        if e['nbytes'] != int(np.prod(e['shape'])) * size:
            raise AssertionError(f'{name}: nbytes {e["nbytes"]} != shape {e["shape"]}*{size}')
        a = np.frombuffer(raw, dtype=np.dtype(e['dtype']))
        return a.reshape(shape or e['shape']).copy()

    def check_byte_budget(self) -> bool:
        es = self.header['entries']
        last = es[-1]
        assert last['offset'] + last['nbytes'] == self.size, (
            f'last end {last["offset"] + last["nbytes"]} != size {self.size}')
        prev_end = self.data0
        for e in es:
            assert e['offset'] >= prev_end, f'overlap at {e["name"]}'
            prev_end = e['offset'] + e['nbytes']
        return True

    def zero_padding(self) -> tuple[int, int]:
        es = self.header['entries']
        n = es[0]['offset'] - self.data0
        self.f.seek(self.data0)
        pad = self.f.read(n)
        return n, sum(x != 0 for x in pad)


# ------------------------------------------------------ high-level decoders
ATTN_SHAPES = {
    'q': (3072, 2304, 'attn_in'),
    'k': (1024, 2304, 'attn_in'),
    'v': (1024, 2304, 'attn_in'),
    'o': (2304, 3072, 'o_in'),
    'og': (3072, 2304, 'attn_in'),
    'rel': (384, 2304, 'attn_in'),
}


def decode_attn(cont: Container, layer: int, att: str, max_rows: int | None = None) -> np.ndarray:
    """Decode an FV51MAC1 attention weight matrix (4-bit, 5-bit k/v, + EoRA on L06..L17 q/o)."""
    R, C, rot = ATTN_SHAPES[att]
    bits = cont.header['attn_bits'].get(f'L{layer:02d}.{att}', 4)
    prefix = f'L{layer:02d}.attn.{att}'
    pay = cont.blob(prefix + '.pay')
    sc = cont.blob(prefix + '.sc')
    if bits == 4:
        w_rot = decode_4bit_mac_rot(pay, sc, R, C, gsize=128)
    elif bits == 5:
        w_rot = decode_5bit_mac_rot(pay, sc, R, C)
    else:
        raise ValueError(f'Unsupported attn bits={bits}')
    if max_rows is not None:
        w_rot = w_rot[:max_rows]
    sg = cont.blob(f'L{layer:02d}.sg.{rot}')
    Q = cont.blob(f'L{layer:02d}.Q.{rot}')
    w = rot_inv(w_rot, sg, Q)
    if prefix + '.eora_A' in cont.entries:
        eA = cont.blob(prefix + '.eora_A').astype(np.float64)
        eB = cont.blob(prefix + '.eora_B').astype(np.float64)
        if max_rows is not None:
            eA = eA[:max_rows]
        w = w + (eA @ eB)
    return w


def decode_moe_expert(
    cont: Container,
    layer: int,
    side: str,
    expert_id: int,
    cb65k: np.ndarray | None = None,
) -> np.ndarray:
    """Decode one FV51MAC1 MoE expert matrix (side in {'gu', 'dn'}) to plain float64."""
    assert side in ('gu', 'dn')
    R = 2304
    ntr, C, col_r, col_o = (4, 2304, 0, 2) if side == 'gu' else (2, 1152, 1, 3)
    meta = cont.blob(f'L{layer:02d}.moe.meta', (128, 4))
    r = int(meta[expert_id, col_r])
    off = int(meta[expert_id, col_o])
    nbytes = R * ntr * 18 * r
    raw = np.frombuffer(cont.read_slice(f'L{layer:02d}.moe.{side}_pay', off, nbytes), dtype=np.uint8)
    srv_tiles = untile_trellis_mac(raw, R, ntr, r)
    idxs = unpack_trellis_tb(srv_tiles.reshape(R * ntr, 18 * r), r, 144, 16)
    if cb65k is None:
        cb65k = expand_hyb_l16_table(cont.blob('exp_lut_i8'), sigma=36.0)
    al = cont.blob(f'L{layer:02d}.moe.{side}_al', (128, R)).astype(np.float64)[expert_id]
    w_rot = cb65k[idxs].reshape(R, C) * al[:, None]
    sg = cont.blob(f'L{layer:02d}.sg.{side}')
    Q = cont.blob(f'L{layer:02d}.Q.{side}')
    return rot_inv(w_rot, sg, Q)


def decode_embed_tokens(
    cont: Container,
    token_ids: list[int],
    vcb65k: np.ndarray | None = None,
) -> np.ndarray:
    """Decode arbitrary token rows from the 4-tier FV51MAC1 embedding table."""
    tier = cont.blob('embed.tier_of_tok')
    row = cont.blob('embed.row_of_tok')
    sg = cont.blob('embed.sg')
    Q = cont.blob('embed.Q')
    if vcb65k is None:
        vcb65k = expand_hyb_l16_table(cont.blob('vocab_lut_i8'), sigma=36.0)
    out = np.empty((len(token_ids), 2304), dtype=np.float64)
    for i, tok in enumerate(token_ids):
        t = int(tier[tok])
        r = int(row[tok])
        if t == 0:
            qb = np.frombuffer(cont.read_slice('embed.q4_q', r * 1152, 1152), dtype=np.uint8)
            sc = np.frombuffer(cont.read_slice('embed.q4_sc', r * 36, 36), dtype='<f2').astype(np.float64)
            codes = unpack_nbits(qb, 2304, 4)
            out[i] = rot_inv(NF4[codes] * np.repeat(sc, 128), sg, Q)
        elif t == 1:
            qb = np.frombuffer(cont.read_slice('embed.q3_q', r * 864, 864), dtype=np.uint8)
            sc = np.frombuffer(cont.read_slice('embed.q3_sc', r * 36, 36), dtype='<f2').astype(np.float64)
            codes = unpack_nbits(qb, 2304, 3)
            out[i] = rot_inv(NF3[codes] * np.repeat(sc, 128), sg, Q)
        elif t == 2:
            tb = np.frombuffer(cont.read_slice('embed.tail_p', r * 4 * 126, 4 * 126), dtype=np.uint8).reshape(4, 126)
            al = float(np.frombuffer(cont.read_slice('embed.tail_al', r * 2, 2), dtype='<f2')[0])
            idxs = unpack_trellis_tb(tb, 7, 144, 16)
            out[i] = rot_inv(vcb65k[idxs].reshape(2304) * al, sg, Q)
        elif t == 3:
            out[i] = np.frombuffer(cont.read_slice('embed.t0_w', r * 2304 * 4, 2304 * 4), dtype='<f4').astype(np.float64)
        else:
            raise ValueError(f'Unknown embed tier {t}')
    return out


def decode_head_tokens(
    cont: Container,
    token_ids: list[int],
    vcb65k: np.ndarray | None = None,
) -> np.ndarray:
    """Decode arbitrary token rows from the 4-tier TG=32 FV51MAC1 LM head."""
    inv_perm = cont.blob('head.inv_perm')
    hm = cont.header['head_meta']
    n4, n3, nt = hm['n4'], hm['n3'], hm['nt']
    sg = cont.blob('head.sg')
    Q = cont.blob('head.Q')
    if vcb65k is None:
        vcb65k = expand_hyb_l16_table(cont.blob('vocab_lut_i8'), sigma=36.0)
    out = np.empty((len(token_ids), 2304), dtype=np.float64)
    for i, tok in enumerate(token_ids):
        p = int(inv_perm[tok])
        if p < n4:
            blk, lane = p // 32, p % 32
            pay_blk = np.frombuffer(cont.read_slice('head.t1_pay', blk * 32 * 1152, 32 * 1152), dtype=np.uint8)
            sc_blk = np.frombuffer(cont.read_slice('head.t1_sc', blk * 32 * 18 * 2, 32 * 18 * 2), dtype='<f2')
            w_rot = decode_4bit_mac_rot(pay_blk, sc_blk, 32, 2304, gsize=128)[lane]
            out[i] = rot_inv(w_rot, sg, Q)
        elif p < n4 + n3:
            r = p - n4
            blk, lane = r // 32, r % 32
            pay_blk = np.frombuffer(cont.read_slice('head.t2_pay', blk * 32 * 864, 32 * 864), dtype=np.uint8)
            sc_blk = np.frombuffer(cont.read_slice('head.t2_sc', blk * 32 * 18 * 2, 32 * 18 * 2), dtype='<f2')
            w_rot = decode_3bit_mac_rot(pay_blk, sc_blk, 32, 2304)[lane]
            out[i] = rot_inv(w_rot, sg, Q)
        elif p < n4 + n3 + nt:
            r = p - n4 - n3
            blk, lane = r // 32, r % 32
            pay_blk = np.frombuffer(cont.read_slice('head.t3_pay', blk * 32 * 576, 32 * 576), dtype=np.uint8)
            srv_blk = untile_trellis_mac(pay_blk, 32, 4, 8)
            idxs = unpack_trellis_tb(srv_blk[lane], 8, 144, 16)
            al = float(np.frombuffer(cont.read_slice('head.t3_al', r * 2, 2), dtype='<f2')[0])
            out[i] = rot_inv(vcb65k[idxs].reshape(2304) * al, sg, Q)
        else:
            r = p - (n4 + n3 + nt)
            out[i] = np.frombuffer(cont.read_slice('head.t0_w', r * 2304 * 2, 2304 * 2), dtype='<f2').astype(np.float64)
    return out


def decode_draft_linear(cont: Container, prefix: str) -> np.ndarray:
    """Decode any FEAG3M01 v51_nf4_g128_u4_tg linear weight matrix to float32."""
    ep = cont.entry(prefix + '.pay')
    R, C = ep['orig_shape']
    pay = cont.blob(prefix + '.pay')
    sc = cont.blob(prefix + '.sc').astype(np.float32)
    pay_u = untile_4bit_pay(pay, R, C)
    sc_u = sc.reshape(R // 32, C // 128, 32).transpose(0, 2, 1).reshape(R, C // 128)
    nf4_f32 = np.asarray(cont.header['config']['nf4_centroids_f32'], dtype=np.float32)
    codes = np.empty((R, C), dtype=np.uint8)
    codes[:, 0::2] = pay_u & 0xF
    codes[:, 1::2] = pay_u >> 4
    return nf4_f32[codes] * np.repeat(sc_u, 128, axis=1)


# ---------------------------------------------------------------- self-tests
def self_test(weights: str, ref_dir: str | None = None) -> None:
    c = Container(weights)
    print(f'file {c.path.name} size {c.size} magic {c.magic!r} json={c.is_json}')
    if not c.is_json:
        print(f'PASS server header probe: magic={c.magic!r} hlen={c.hlen} data0={c.data0}')
        c.close()
        return

    assert c.check_byte_budget(), 'byte budget'
    print('PASS byte budget: entries cover EOF exactly')
    pad_n, pad_nz = c.zero_padding()
    assert pad_nz == 0, f'pad nonzero {pad_nz}/{pad_n}'
    print(f'PASS zero padding {pad_n} B before first entry')
    h = c.header

    if c.magic == b'FV51MAC1':
        tc = h['config']['text_config']
        assert tc['hidden_size'] == 2304 and tc['num_hidden_layers'] == 24
        assert tc['n_routed_experts'] == 128 and tc['num_experts_per_tok'] == 8
        assert tc['intermediate_size'] == 1152 and tc['vocab_size'] == 201024
        assert len(h['entries']) == 1149
        five = sorted(k for k, v in h['attn_bits'].items() if v == 5)
        assert len(five) == 24 and set(five) == {f'L{i:02d}.{t}' for i in range(6, 18) for t in ('k', 'v')}
        print('PASS config & attn_bits: 24 layers, 128 experts top-8, L06..L17 k/v 5-bit (24 tensors)')

        for li in range(24):
            m = c.blob(f'L{li:02d}.moe.meta', (128, 4))
            assert m[:, :2].min() >= 4 and m[:, :2].max() <= 8
            gu = c.entries[f'L{li:02d}.moe.gu_pay']['nbytes']
            dn = c.entries[f'L{li:02d}.moe.dn_pay']['nbytes']
            assert int(m[:, 0].sum()) * 663552 // 4 == gu
            assert int(m[:, 1].sum()) * 331776 // 4 == dn
            assert gu - int(m[-1, 2]) == int(m[-1, 0]) * 663552 // 4
            assert dn - int(m[-1, 3]) == int(m[-1, 1]) * 331776 // 4
        print('PASS MoE meta: 24 layers, rates 4..8, cumulative offsets cover payload bytes')

        # mix16_bijective bijection & codebook expansion checks
        m_all = mix16_bijective(np.arange(65536, dtype=np.uint32))
        assert np.unique(m_all).size == 65536 and m_all[0] == 0 and m_all[1] == 0x7DEA
        ecb65k = expand_hyb_l16_table(c.blob('exp_lut_i8'), sigma=36.0)
        vcb65k = expand_hyb_l16_table(c.blob('vocab_lut_i8'), sigma=36.0)
        assert ecb65k.shape == (65536, 4) and vcb65k.shape == (65536, 4)
        print('PASS mix16_bijective (Wellons lowbias16) & 65536x4 codebook expansion')

        # Rotations & R51 roundtrip
        rng = np.random.default_rng(1)
        for li in (0, 6, 11, 17, 23):
            for seed in ('attn_in', 'o_in', 'gu', 'dn'):
                sg = c.blob(f'L{li:02d}.sg.{seed}')
                Q = c.blob(f'L{li:02d}.Q.{seed}')
                assert set(np.unique(sg)) <= {-1.0, 1.0}
                assert np.abs(Q @ Q.T - np.eye(Q.shape[0])).max() < 1e-5
        x = rng.standard_normal(2304)
        sg0, Q0 = c.blob('L00.sg.attn_in'), c.blob('L00.Q.attn_in')
        assert np.abs(rot_fwd(rot_inv(x, sg0, Q0), sg0, Q0) - x).max() < 1e-5
        print('PASS R51 rotations: orthogonal Q, +-1 sg, exact fwd/inv roundtrip')

        # Trellis unpack sanity across all rates 4..8
        for r in (4, 5, 6, 7, 8):
            row = rng.integers(0, 256, size=(2, 18 * r), dtype=np.uint8)
            idxs = unpack_trellis_tb(row, r, 144, 16)
            assert idxs.shape == (2, 144) and idxs.min() >= 0 and idxs.max() <= 0xFFFF
        print('PASS trellis tail-biting unpack: rates 4..8 (18*r B -> 144 u16)')

        # Embed / head / EoRA / side structural checks
        tier = c.blob('embed.tier_of_tok')
        row = c.blob('embed.row_of_tok')
        cnt = [int((tier == t).sum()) for t in range(4)]
        assert cnt == [16384, 32768, 150848, 58]
        inv = c.blob('head.inv_perm')
        assert inv.size == 200058 and int(inv.min()) == 0 and int(inv.max()) == 200057
        assert len([n for n in c.entries if '.eora_' in n]) == 48
        assert h['n_side'] == sum(1 for n in c.entries if n.startswith('side.'))
        print(f'PASS embed/head/EoRA/side structure: embed={cnt}, EoRA=48, side={h["n_side"]}')

        if ref_dir:
            rp = Path(ref_dir)
            # Attention 4-bit, 5-bit k/v, and EoRA q/o parity across L00, L06, L11, L17, L23
            attn_checked = 0
            attn_maxerr = 0.0
            for li in (0, 6, 11, 17, 23):
                for att, suf in (('q', 'q_proj'), ('k', 'k_proj'), ('v', 'v_proj'),
                                 ('o', 'o_proj'), ('og', 'o_gate'), ('rel', 'rpb_proj')):
                    p = rp / f'full_L{li:02d}_{suf}.npy'
                    if not p.exists():
                        continue
                    ref = np.load(p)[:64].astype(np.float64)
                    got = decode_attn(c, li, att, max_rows=64)
                    err = float(np.abs(got - ref).max())
                    corr = float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
                    assert err < 1e-5 and corr > 0.999999, (li, att, corr, err)
                    attn_maxerr = max(attn_maxerr, err)
                    attn_checked += 1
            if attn_checked:
                print(f'PASS attention parity ({attn_checked} matrices: 4b/5b/EoRA): maxerr={attn_maxerr:.3g}')

            # MoE full dense expert parity (L00 gu e0 & dn e0)
            for side, fn in (('gu', 'L00_moe_gu_e0.npy'), ('dn', 'L00_moe_dn_e0.npy')):
                p = rp / fn
                if p.exists():
                    ref = np.load(p)[0].astype(np.float64)
                    got = decode_moe_expert(c, 0, side, 0, cb65k=ecb65k)
                    err = float(np.abs(got - ref).max())
                    corr = float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
                    assert corr > 0.99999 and err < 1e-3, (side, corr, err)
                    print(f'PASS MoE L00.{side} e0 dense parity: corr={corr:.6f} maxerr={err:.3g}')

            # Embed 4-tier parity
            pe = rp / 'full_embed_rows.npy'
            if pe.exists():
                ref = np.load(pe).astype(np.float64)
                got = decode_embed_tokens(c, [0, 1, 16384, 49152, 200000, 200057], vcb65k=vcb65k)
                err = float(np.abs(got - ref).max())
                assert err < 1e-5, err
                print(f'PASS embed parity (tiers 0/2/3, 6 rows): maxerr={err:.3g}')

            # Head 4-tier parity
            ph = rp / 'full_head_rows.npy'
            if ph.exists():
                ref = np.load(ph).astype(np.float64)
                got = decode_head_tokens(c, [0, 1, 32768, 65536, 100000, 200057], vcb65k=vcb65k)
                err = float(np.abs(got - ref).max())
                assert err < 1e-5, err
                print(f'PASS head parity (all 4 tiers t1/t2/t3/t0, 6 rows): maxerr={err:.3g}')
    else:
        cfg = h['config']
        assert cfg['arch'] == 'eagle3_v2_nf4_g128_v2'
        assert cfg['hidden_size'] == 2304 and cfg['num_hidden_layers'] == 3
        assert cfg['intermediate_size'] == 9216 and cfg['vocab_size'] == 200058
        assert cfg['rot_mode'] == 'none' and cfg['nf4_gsize'] == 128
        assert cfg['layer_windows'] == [1024, 8192, 1024]
        assert cfg['target_layer_ids'] == [17, 29, 41, 48]
        assert len(h['entries']) == 90 and h['entries'][0]['offset'] == 65536
        assert np.allclose(cfg['nf4_centroids_f32'], NF4, atol=1e-6)
        assert c.blob('vocab_ids').shape == (32826,) and c.blob('tok_to_sub').shape == (200058,)
        assert c.blob('conf.w0').shape == (128, 2307) and c.blob('fuse_ch_weight').shape == (4, 4, 2304)
        print('PASS draft config & tensors: 3 layers, 90 entries, NF4 centroids, sub-vocab 32826, 4-tap fusion')

        if ref_dir:
            p = Path(ref_dir) / 'draft_E0_q_proj_head64.npy'
            if p.exists():
                ref = np.load(p).astype(np.float32)
                got = decode_draft_linear(c, 'E0.attn.q_proj')[:ref.shape[0]]
                err = float(np.abs(got - ref).max())
                assert err == 0.0, err
                print(f'PASS draft E0.attn.q_proj full-row u4_tg parity ({ref.shape[0]}x2304): maxerr={err:.3g}')
    c.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--ref-refs-dir', default=None)
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args(argv)
    if a.self_test or not a.ref_refs_dir:
        self_test(a.weights, a.ref_refs_dir)


if __name__ == '__main__':
    main()
