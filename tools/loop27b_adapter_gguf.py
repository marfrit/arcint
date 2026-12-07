#!/usr/bin/env python3
"""loop27b_adapter_gguf.py — the 27B loop adapter as the flat tensors and typed
keys of a `qwen35_loop` GGUF.

Input:  ckpt_final.safetensors (+ its ckpt_final.json sidecar, v3 or v3.1)
Output: a qwen35_loop GGUF — either a standalone fragment carrying only the loop
        tensors, or (--base-gguf) the SERVED file: the trunk's tensors and
        metadata byte-verbatim, the loop tensors appended, general.architecture
        moved to qwen35_loop and the trunk's qwen35.* hparams mirrored under the
        new prefix.

The contract is the landed loader: contrib/llama.cpp/patches/0306-qwen35-loop-loader.patch
(`src/models/qwen35-loop.cpp::load_arch_tensors`) plus the LoopCD keys of 0314.
Names come from that patch's LLM_TENSOR_NAMES, shapes from its tensor table,
metadata keys from its LLM_KV list; SPEC-looped-27b.md §8.1 is the mapping and
§1.1/§3.1 are the census and the file-format traps.

File-format traps, both pinned by measurement on ref/q27_ckpt_final_header.json
(header-only, 682 tensors, all F32):
  * GGUF tensor names carry NO `.weight` suffix. The adapter writes `.weight` on
    the RMSNorm leaves only (workspace_entry.norm_s.weight, norm_a.weight,
    core_steps.N.mixer.norm.weight); the LoRA and gate leaves have no suffix.
    A trailing `.weight` is stripped wherever it appears, and is not required:
    both spellings map to the same target.
  * `nn.RMSNorm` weights are DIRECT multipliers. No alesha-v3 `+1` shift, no
    re-encoding of any kind: the payload bytes go through unchanged.
  * GGUF dims are `[in,out]`, the reversal of the checkpoint's row-major
    `[out,in]`. Reversing the dims and copying the bytes verbatim is the same
    logical matrix, so the gate axis `[7,5120] -> [5120,7]` and the LoRA axes
    `[16,in] -> [in,16]` need no element permutation.

Metadata values come from the sidecar, never from a code default (operator
decision 1): a knob neither sidecar states is refused, not defaulted. Two
exceptions are spelled out in `plan_metadata()`: `loop.t_max` and the LoopCD
knobs are OPTIONAL, because the sidecars of both artifacts state neither and the
loader documents its own behaviour for an absent key.

Standard library only, as tools/loop_adapter_gguf.py (the FX-conv precedent this
ports): no torch, no numpy, no safetensors package, no gguf-py.
"""
import argparse
import json
import os
import re
import struct
import sys

ARCH = "qwen35_loop"
TRUNK_ARCH = "qwen35"
DROP_PREFIXES = ("dflash_bridges.",)          # sidecar: enable_dflash_bridges false
ALIGN = 32
CHUNK = 64 << 20
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_FIXED = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4, T_BOOL: 1,
          T_U64: 8, T_I64: 8, T_F64: 8}
_FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
        T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
        6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
        11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
        14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 30: ("BF16", 1, 2),
        16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
        19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
        22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
        25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
        29: ("IQ1_M", 256, 56), 39: ("MXFP4", 32, 17), 41: ("Q1_0", 128, 18),
        42: ("Q2_0", 64, 18)}
F32 = 0
ST_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2,
                  "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
ST_DTYPE_GGML = {"F32": 0, "F16": 1, "BF16": 30}
FILE_TYPE_ALL_F32 = 0

SPEC_CENSUS = 682                             # SPEC 1.1, measured on the header dump


class SpecError(Exception):
    """A tensor this contract cannot place, a knob no sidecar states, a count
    that does not add up. Always fatal: a loop file that is quietly short loads
    as a model that quietly differs."""


# ------------------------------------------------------------------ GGUF read

def _u32(f):
    return struct.unpack("<I", f.read(4))[0]


def _u64(f):
    return struct.unpack("<Q", f.read(8))[0]


def _str(f):
    return f.read(_u64(f)).decode("utf-8")


def _skip_value(f, t):
    if t in _FIXED:
        f.seek(_FIXED[t], 1)
    elif t == T_STR:
        f.seek(_u64(f), 1)
    elif t == T_ARR:
        et = _u32(f)
        n = _u64(f)
        if et in _FIXED:
            f.seek(_FIXED[et] * n, 1)
        else:
            for _ in range(n):
                _skip_value(f, et)
    else:
        raise SpecError("gguf value type %d" % t)


def nbytes(dims, ty):
    if ty not in GGML:
        raise SpecError("ggml type %d is not known to this tool" % ty)
    _, blk, bsz = GGML[ty]
    n = 1
    for d in dims:
        n *= d
    if dims and dims[0] % blk:
        raise SpecError("row of %d values is not a multiple of the type's block %d" % (dims[0], blk))
    return n // blk * bsz


class Tensor:
    def __init__(self, name, dims, ty, chunks, size=None):
        self.name, self.dims, self.type = name, list(dims), ty
        self.chunks = chunks if callable(chunks) else (lambda: chunks)
        self.size = nbytes(self.dims, ty) if size is None else size

    def data(self):
        return b"".join(bytes(c) for c in self.chunks())


class Gguf:
    """A GGUF file's header: metadata as raw bytes (kept verbatim) and the tensor table."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise SpecError("%s: not a GGUF file" % path)
            self.version = _u32(f)
            if self.version < 2:
                raise SpecError("GGUF version %d" % self.version)
            n_t, n_kv = _u64(f), _u64(f)
            self.kv = []
            for _ in range(n_kv):
                key = _str(f)
                t = _u32(f)
                a = f.tell()
                _skip_value(f, t)
                b = f.tell()
                f.seek(a)
                self.kv.append([key, t, f.read(b - a)])
            self.infos = []
            for _ in range(n_t):
                name = _str(f)
                dims = [_u64(f) for _ in range(_u32(f))]
                ty = _u32(f)
                off = _u64(f)
                self.infos.append((name, dims, ty, off))
            pos = f.tell()
        self.alignment = self.scalar("general.alignment", ALIGN)
        self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment
        self.names = [i[0] for i in self.infos]

    def has(self, key):
        return any(e[0] == key for e in self.kv)

    def entry(self, key):
        for k, t, raw in self.kv:
            if k == key:
                return t, raw
        raise SpecError("%s: no metadata key %s" % (self.path, key))

    def scalar(self, key, default=None):
        for k, t, raw in self.kv:
            if k == key:
                if t not in _FMT:
                    raise SpecError("%s is not a numeric scalar (type %d)" % (key, t))
                return struct.unpack(_FMT[t], raw)[0]
        if default is None:
            raise SpecError("%s: no metadata key %s" % (self.path, key))
        return default

    def text(self, key, default=None):
        for k, t, raw in self.kv:
            if k == key:
                if t != T_STR:
                    raise SpecError("%s is not a string (type %d)" % (key, t))
                return raw[8:].decode("utf-8")
        if default is None:
            raise SpecError("%s: no metadata key %s" % (self.path, key))
        return default

    def value(self, key):
        t, raw = self.entry(key)
        if t == T_STR:
            return raw[8:].decode("utf-8")
        if t == T_BOOL:
            return bool(raw[0])
        if t in _FMT:
            return struct.unpack(_FMT[t], raw)[0]
        raise SpecError("%s: not a scalar (type %d)" % (key, t))

    def info(self, name):
        for i in self.infos:
            if i[0] == name:
                return i
        raise SpecError("%s: no tensor %s" % (self.path, name))

    def tensor(self, name):
        _, dims, ty, off = self.info(name)
        size = nbytes(dims, ty)
        path, start = self.path, self.data_start + off

        def chunks():
            with open(path, "rb") as f:
                f.seek(start)
                left = size
                while left:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        raise SpecError("%s: %s is cut short" % (path, name))
                    left -= len(b)
                    yield b
        return Tensor(name, dims, ty, chunks, size)


# ----------------------------------------------------------------- GGUF write

def _wstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc(key, kind, value):
    if kind == "u32":
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SpecError("%s: %r is not a non-negative integer" % (key, value))
        return T_U32, struct.pack("<I", value)
    if kind == "i32":
        return T_I32, struct.pack("<i", int(value))
    if kind in ("f32", "float"):
        return T_F32, struct.pack("<f", float(value))
    if kind == "f64":
        return T_F64, struct.pack("<d", float(value))
    if kind == "bool":
        return T_BOOL, struct.pack("<?", bool(value))
    if kind == "str":
        if not isinstance(value, str):
            raise SpecError("%s: %r is not a string" % (key, value))
        return T_STR, _wstr(value)
    raise SpecError("%s: no such metadata kind %r" % (key, kind))


def upsert(kv, key, kind, value):
    t, raw = enc(key, kind, value)
    for e in kv:
        if e[0] == key:
            e[1], e[2] = t, raw
            return
    kv.append([key, t, raw])


def write_gguf(path, kv, tensors, align=ALIGN):
    names = [t.name for t in tensors]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise SpecError("a tensor name twice in the output: %s" % ", ".join(dup[:4]))
    head = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv))]
    for k, t, raw in kv:
        head += [_wstr(k), struct.pack("<I", t), raw]
    off = 0
    for t in tensors:
        head += [_wstr(t.name), struct.pack("<I", len(t.dims)),
                 b"".join(struct.pack("<Q", d) for d in t.dims),
                 struct.pack("<I", t.type), struct.pack("<Q", off)]
        off += (t.size + align - 1) // align * align
    blob = b"".join(head)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
        f.write(b"\0" * (-len(blob) % align))
        for t in tensors:
            n = 0
            for c in t.chunks():
                f.write(c)
                n += len(c)
            if n != t.size:
                raise SpecError("%s: wrote %d bytes of %d" % (t.name, n, t.size))
            f.write(b"\0" * (-n % align))
    os.replace(tmp, path)


# ------------------------------------------------------------ safetensors read

def prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


class Safetensors:
    """Sharded safetensors, payload addressed by byte range (never loaded whole)."""

    def __init__(self, paths):
        self.t = {}
        for p in paths:
            size = os.path.getsize(p)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if n == 0 or 8 + n > size:
                    raise SpecError("%s: header length %d does not fit the file (%d B)" % (p, n, size))
                header = json.loads(f.read(n))
            data_start = 8 + n
            for k, v in header.items():
                if k == "__metadata__":
                    continue
                if k in self.t:
                    raise SpecError("%s: %s is in two shards" % (p, k))
                if v["dtype"] not in ST_DTYPE_BYTES:
                    raise SpecError("%s: %s is %s, a dtype this tool does not know" % (p, k, v["dtype"]))
                a, b = v["data_offsets"]
                if b < a or data_start + b > size:
                    raise SpecError("%s: %s is cut short, bytes [%d,%d) of a %d B file"
                                    % (p, k, data_start + a, data_start + b, size))
                shape = list(v["shape"])
                if b - a != prod(shape) * ST_DTYPE_BYTES[v["dtype"]]:
                    raise SpecError("%s: %s has shape %s of %s but %d bytes"
                                    % (p, k, shape, v["dtype"], b - a))
                self.t[k] = (p, v["dtype"], shape, data_start + a, b - a)

    def names(self):
        return list(self.t)

    def raw(self, name):
        return b"".join(self.chunks(name))

    def chunks(self, name):
        path, _dt, _shape, start, size = self.t[name]

        def gen():
            with open(path, "rb") as f:
                f.seek(start)
                left = size
                while left:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        raise SpecError("%s: %s is cut short" % (path, name))
                    left -= len(b)
                    yield b
        return gen()


# ---------------------------------------------------------------- the naming

RE_ENTRY = re.compile(r"^workspace_entry\.([a-z_]+?)(?:\.weight)?$")
RE_MIXER = re.compile(r"^core_steps\.(\d+)\.mixer\.([a-z_]+?)(?:\.weight)?$")
RE_CORE = re.compile(r"^core_steps\.(\d+)\.layer\.(linear_attn|self_attn|mlp)\.([a-z_]+)\."
                     r"(lora_a|lora_b|pass_delta|rem_delta)(?:\.weight)?$")
RE_CODA = re.compile(r"^coda\.(\d+)\.(linear_attn|self_attn|mlp)\.([a-z_]+)\."
                     r"(lora_a|lora_b|pass_delta|rem_delta)(?:\.weight)?$")

ENTRY_LEAF = {"norm_s": "norm_s", "norm_a": "norm_a",
              "g_state_base": "g_state_base", "g_state_pass": "g_state_pass",
              "g_state_rem": "g_state_rem", "g_mix_base": "g_mix_base",
              "g_mix_pass": "g_mix_pass", "g_mix_rem": "g_mix_rem",
              "entry_a": "a", "entry_b": "b"}
MIXER_LEAF = {"norm": "norm", "gamma": "gamma", "delta_kappa": "delta_kappa",
              "gamma_pass": "gamma_pass", "gamma_rem": "gamma_rem",
              "dkappa_pass": "dkappa_pass", "dkappa_rem": "dkappa_rem",
              "mix_a": "a", "mix_b": "b"}
LORA_LEAF = {"lora_a": "a", "lora_b": "b", "pass_delta": "pass", "rem_delta": "rem"}
# the adapter's module.project, in the short form of SPEC 8.1. out_proj is the GDN
# output row and maps to `gate`, the loader's LORA_GATE group; there is no gate_proj here.
SITE = {("linear_attn", "in_proj_qkv"): "qkv", ("linear_attn", "in_proj_a"): "ra",
        ("linear_attn", "in_proj_b"): "rb", ("linear_attn", "out_proj"): "gate",
        ("self_attn", "q_proj"): "q", ("self_attn", "k_proj"): "k",
        ("self_attn", "v_proj"): "v", ("self_attn", "o_proj"): "o",
        ("mlp", "up_proj"): "up", ("mlp", "down_proj"): "down"}
# leaf -> the shape class the loader's table expects (checked in check_shapes)
KIND_GATE = "gate"          # [axis, gate_slots]
KIND_VECTOR = "vector"      # [n_embd]
KIND_LORA_A = "lora_a"      # [d_in, lora_rank]
KIND_LORA_B = "lora_b"      # [lora_rank, d_out]
KIND_LORA_SLOT = "slot"     # [lora_rank, gate_slots]


def target_shape(key, cfg):
    """(target name, kind) of one adapter key, or None to drop it. Raises on a key
    this contract cannot place, naming it."""
    m = RE_ENTRY.match(key)
    if m:
        leaf = m.group(1)
        if leaf not in ENTRY_LEAF:
            raise SpecError("%s: no loop tensor is named for that workspace_entry leaf "
                            "(known: %s)" % (key, ", ".join(sorted(ENTRY_LEAF))))
        return "loop_entry_%s" % ENTRY_LEAF[leaf], _entry_kind(leaf)
    m = RE_MIXER.match(key)
    if m:
        n, leaf = int(m.group(1)), m.group(2)
        if leaf not in MIXER_LEAF:
            raise SpecError("%s: no loop tensor is named for that mixer leaf "
                            "(known: %s)" % (key, ", ".join(sorted(MIXER_LEAF))))
        if not 0 <= n < cfg["core_end"] - cfg["core_start"]:
            raise SpecError("%s: core_steps.%d is outside the loop window %d..%d (%d steps)"
                            % (key, n, cfg["core_start"], cfg["core_end"] - 1,
                               cfg["core_end"] - cfg["core_start"]))
        return "blk.%d.loop_mix_%s" % (cfg["core_start"] + n, MIXER_LEAF[leaf]), _mixer_kind(leaf)
    m = RE_CORE.match(key)
    if m:
        return _lora_target(key, int(m.group(1)), m.group(2), m.group(3), m.group(4), cfg, True)
    m = RE_CODA.match(key)
    if m:
        return _lora_target(key, int(m.group(1)), m.group(2), m.group(3), m.group(4), cfg, False)
    for p in DROP_PREFIXES:
        if key.startswith(p):
            if cfg["dflash"]:
                raise SpecError("%s: the sidecar enables dflash_bridges, but this schema has no "
                                "tensor for them" % key)
            return None
    raise SpecError("%s: unknown adapter prefix; this tool reads workspace_entry, core_steps and "
                    "coda only" % key)


def _lora_target(key, idx, module, proj, leaf, cfg, core):
    short = SITE.get((module, proj))
    if short is None:
        raise SpecError("%s: no site short form for %s.%s; the 27B loop has %s"
                        % (key, module, proj, ", ".join(sorted("%s.%s" % s for s in SITE))))
    if core:
        if not 0 <= idx < cfg["core_end"] - cfg["core_start"]:
            raise SpecError("%s: core_steps.%d is outside the loop window %d..%d (%d steps)"
                            % (key, idx, cfg["core_start"], cfg["core_end"] - 1,
                               cfg["core_end"] - cfg["core_start"]))
        blk = cfg["core_start"] + idx
    else:
        if not 0 <= idx < cfg["coda_lora_layers"]:
            raise SpecError("%s: coda.%d is outside 0..%d (loop.coda_lora_layers %d)"
                            % (key, idx, cfg["coda_lora_layers"] - 1, cfg["coda_lora_layers"]))
        blk = cfg["core_end"] + idx
        if leaf in ("pass_delta", "rem_delta"):
            raise SpecError("%s: the coda carries no per-pass gates (SPEC 8.1: lora_a/lora_b only); "
                            "blk.%d is a coda block" % (key, blk))
    return "blk.%d.lora_%s_%s" % (blk, short, LORA_LEAF[leaf]), _lora_kind(leaf)


def _entry_kind(leaf):
    if leaf.endswith("_pass") or leaf.endswith("_rem"):
        return KIND_GATE
    if leaf in ("entry_a", "entry_b"):
        return KIND_LORA_A if leaf == "entry_a" else KIND_LORA_B
    return KIND_VECTOR


def _mixer_kind(leaf):
    if leaf.endswith("_pass") or leaf.endswith("_rem"):
        return KIND_GATE
    if leaf in ("mix_a", "mix_b"):
        return KIND_LORA_A if leaf == "mix_a" else KIND_LORA_B
    return KIND_VECTOR


def _lora_kind(leaf):
    return {"lora_a": KIND_LORA_A, "lora_b": KIND_LORA_B,
            "pass_delta": KIND_LORA_SLOT, "rem_delta": KIND_LORA_SLOT}[leaf]


def check_shape(key, target, kind, shape, dims, cfg, h):
    """The shape the loader's table demands, read off the CHECKPOINT: the ggml dims
    are its reversal. The rank axis and the gate axis are the two a wrong flip
    moves, so each refusal names the tensor, the key, both shapes and the number."""
    gs, R = cfg["gate_slots"], cfg["lora_rank"]
    if target == "loop_entry_a":
        want, at = [cfg["entry_rank"], 2 * h], None
    elif target == "loop_entry_b":
        want, at = [h, cfg["entry_rank"]], None
    elif target.endswith(".loop_mix_a"):
        want, at = [cfg["mixer_rank"], h], None
    elif target.endswith(".loop_mix_b"):
        want, at = [h, cfg["mixer_rank"]], None
    elif kind == KIND_VECTOR:
        want, at = [h], None
    elif kind == KIND_GATE:
        want, at = [gs, h], None
    elif kind == KIND_LORA_SLOT:
        want, at = [gs, R], None
    elif kind == KIND_LORA_A:                       # [rank, d_in]: d_in is the trunk's
        want, at = [R, shape[1]], 0
    else:                                           # KIND_LORA_B: [d_out, rank]
        want, at = [shape[0], R], 1
    if at is not None and shape[at] != R:
        raise SpecError("%s -> %s: rank axis %d of checkpoint shape %s disagrees with loop.lora_rank "
                        "%d (want %s, ggml dims %s)" % (key, target, shape[at], shape, R, want,
                                                        list(reversed(want))))
    if want != shape:
        why = (": loop.gate_slots is %d and n_embd %d" % (gs, h)) if kind in (KIND_GATE, KIND_LORA_SLOT) \
            else ""
        raise SpecError("%s -> %s: checkpoint shape %s, the loader's table says %s (ggml dims %s) "
                        "for key %s%s" % (key, target, shape, want, list(reversed(want)), target, why))




# ------------------------------------------------------------- sidecar metadata

# (gguf suffix, sidecar knob names, kind, required)
LOOP_KEYS = [
    ("start", ("core_start",), "u32", True),
    ("end", ("core_end",), "u32", True),
    ("count", ("num_passes", "n_passes"), "u32", True),
    ("max_passes", ("max_passes",), "u32", True),
    ("entry_rank", ("entry_rank",), "u32", True),
    ("mixer_rank", ("mixer_rank",), "u32", True),
    ("lora_rank", ("lora_rank",), "u32", True),
    ("lora_alpha", ("lora_alpha",), "f32", True),
    ("coda_lora_layers", ("coda_lora_layers",), "u32", True),
]
# stated by neither artifact: optional, and written only when the sidecar states them
OPTIONAL_KEYS = [
    ("t_max", ("T_max", "t_max", "max_passes_served"), "u32"),
    ("cd_omega", ("loop_cd_omega", "cd_omega"), "f32"),
    ("cd_ref", ("loop_cd_ref", "cd_ref"), "str"),
    ("cd_rms_match", ("loop_cd_rms_match", "cd_rms_match", "rms_match_streams"), "bool"),
    ("cd_thinking", ("loop_cd_thinking", "cd_thinking"), "bool"),
    ("cd_outlier", ("loop_cd_outlier_thresh", "cd_outlier_thresh"), "f32"),
    ("varying", ("varying",), "bool"),
]
# keys of other architectures the loader refuses; a sidecar that states them is a
# sidecar for a different schema, so saying so beats writing a file that will not load
NOT_KEYS = {"gate_rank": "retired for qwen35_loop (0306 refuses it)",
            "hc_count": "Flash-Next's hyper-connection count, not this arch",
            "residual_mix_rank": "Flash-Next's"}


def knob(sidecar, names):
    """A knob from loop_config, then the top level. Never from a default
    (operator decision 1)."""
    for src, label in ((sidecar.get("loop_config"), "loop_config"), (sidecar, "top level")):
        if isinstance(src, dict):
            for n in names:
                if n in src:
                    return src[n], "%s.%s" % (label, n)
    return None, None


def plan_metadata(sidecar, overrides):
    """{suffix: (kind, value, whence)} of `<arch>.loop.*`, plus the resolved window."""
    cfg = {}
    for suffix, names, kind, _req in LOOP_KEYS:
        val, whence = knob(sidecar, names)
        if val is None:
            raise SpecError("loop.%s: no sidecar states %s; the tool has no default for it"
                            % (suffix, " or ".join(names)))
        if kind == "u32" and isinstance(val, float) and val.is_integer():
            val = int(val)
        cfg[suffix] = (kind, val, whence)
    for suffix, reason in sorted(NOT_KEYS.items()):
        val, whence = knob(sidecar, [suffix])
        if val is not None:
            raise SpecError("loop.%s: %s (%s states it); this schema does not carry it"
                            % (suffix, reason, whence))
    out = dict(cfg)
    for suffix, names, kind, req in [(s, n, k, False) for s, n, k in OPTIONAL_KEYS]:
        if suffix in out:
            continue
        val, whence = knob(sidecar, names)
        if val is None:
            continue                     # optional: absent is the loader's documented default
        if kind == "u32" and isinstance(val, float) and val.is_integer():
            val = int(val)
        out[suffix] = (kind, val, whence)
    for suffix, (kind, val) in overrides.items():
        out[suffix] = (kind, val, "command line")
    # gate_slots is not a sidecar knob: 0306 requires max_passes - 1 and refuses anything else
    out["gate_slots"] = ("u32", out["max_passes"][1] - 1, "loop.max_passes - 1 (0306)")
    if not (0 < out["start"][1] < out["end"][1]):
        raise SpecError("core_start %r / core_end %r is not a window"
                        % (out["start"][1], out["end"][1]))
    if not 0 < out["coda_lora_layers"][1]:
        raise SpecError("coda_lora_layers %r is not a count" % out["coda_lora_layers"][1])
    if out.get("varying", ("bool", False))[1]:
        raise SpecError("loop.varying true: the 27B adapter varies per PASS, not per block; "
                        "0306 refuses this file")
    return {
        "meta": out,
        "core_start": out["start"][1], "core_end": out["end"][1],
        "coda_lora_layers": out["coda_lora_layers"][1],
        "gate_slots": out["gate_slots"][1], "lora_rank": out["lora_rank"][1],
        "entry_rank": out["entry_rank"][1], "mixer_rank": out["mixer_rank"][1],
        "dflash": bool(sidecar.get("loop_config", {}).get("enable_dflash_bridges", False)),
    }


# ------------------------------------------------------------------- building

def plan(adapter, sidecar_path, mode=None, base=None, overrides=None, census=SPEC_CENSUS):
    """The tensor placement and the metadata, without writing anything."""
    with open(sidecar_path) as f:
        sidecar = json.load(f)
    if mode:
        with open(mode) as f:
            for k, v in json.load(f).items():
                sidecar.setdefault(k, v)
    cfg = plan_metadata(sidecar, overrides or {})
    st = Safetensors(adapter if isinstance(adapter, list) else [adapter])

    h = None
    for leaf in ("workspace_entry.norm_s", "workspace_entry.norm_a"):
        for k in st.names():
            if k.startswith(leaf):
                s = st.t[k][2]
                if len(s) != 1:
                    raise SpecError("%s: shape %s, an RMSNorm weight is 1-D" % (k, s))
                h = s[0] if h is None else h
                if s[0] != h:
                    raise SpecError("%s: n_embd %d, the entry norm says %d" % (k, s[0], h))
    if h is None:
        raise SpecError("%s carries no workspace_entry norms; n_embd cannot be resolved"
                        % ", ".join(adapter if isinstance(adapter, list) else [adapter]))
    if base is not None:
        for key in (TRUNK_ARCH + ".embedding_length", ARCH + ".embedding_length"):
            if base.has(key):
                if base.scalar(key) != h:
                    raise SpecError("%s: %s is %d, the adapter's n_embd is %d"
                                    % (base.path, key, base.scalar(key), h))
                break

    placed, dropped, groups = [], [], {}
    for name in sorted(st.names()):
        got = target_shape(name, cfg)
        if got is None:
            dropped.append(name)
            continue
        tgt, kind = got
        _p, dt, shape, _start, size = st.t[name]
        if ST_DTYPE_GGML.get(dt) != F32:
            raise SpecError("%s is %s; the loop tensor table is F32 (SPEC 1.1)" % (name, dt))
        dims = list(reversed(shape))
        if len(dims) == 1:
            dims = list(shape)
        check_shape(name, tgt, kind, shape, dims, cfg, h)
        placed.append((name, tgt, dims, size))
        grp = group_of(tgt, cfg["core_end"])
        groups[grp] = groups.get(grp, 0) + 1
    if not placed:
        raise SpecError("%s carries no loop tensors (workspace_entry, core_steps, coda)"
                        % ", ".join(adapter if isinstance(adapter, list) else [adapter]))

    # the window and the coda are resolved from the names, then cross-checked (decision 8)
    core_idx, coda_idx, mixer_idx = set(), set(), set()
    for _n, tgt, _d, _s in placed:
        p = tgt.split(".")
        if p[0] == "blk":
            b = int(p[1])
            if ".lora_" in tgt:
                (core_idx if b < cfg["core_end"] else coda_idx).add(b)
            else:
                mixer_idx.add(b)
    if core_idx != set(range(cfg["core_start"], cfg["core_end"])):
        raise SpecError("the names give core layers %s, the sidecar window is %d..%d"
                        % (_span(core_idx), cfg["core_start"], cfg["core_end"] - 1))
    if mixer_idx and mixer_idx != set(range(cfg["core_start"], cfg["core_end"])):
        raise SpecError("the mixers sit on %s, the window is %d..%d"
                        % (_span(mixer_idx), cfg["core_start"], cfg["core_end"] - 1))
    if coda_idx != set(range(cfg["core_end"], cfg["core_end"] + cfg["coda_lora_layers"])):
        raise SpecError("the names give coda layers %s, coda_lora_layers %d says %d..%d"
                        % (_span(coda_idx), cfg["coda_lora_layers"], cfg["core_end"],
                           cfg["core_end"] + cfg["coda_lora_layers"] - 1))
    require_complete(cfg, [tgt for _n, tgt, _d, _s in placed])
    if census and len(st.t) != census:
        raise SpecError("the adapter has %d tensors, the census of SPEC 1.1 is %d"
                        % (len(st.t), census))
    cfg["n_embd"] = h
    cfg["sidecar"] = sidecar
    return {"cfg": cfg, "placed": placed, "dropped": dropped, "groups": groups, "st": st}


def group_of(name, core_end):
    if name.startswith("loop_entry_"):
        return "workspace_entry"
    if ".loop_mix_" in name:
        return "mixer"
    if ".lora_" in name:
        return "core lora" if int(name.split(".")[1]) < core_end else "coda lora"
    return "other"


def _span(idx):
    return "%d..%d" % (min(idx), max(idx)) if idx else "none"


def require_complete(cfg, targets):
    """Every tensor the schema names must exist: a loop file that is quietly short
    loads as a model that quietly differs. Cites the missing tensor by name."""
    have = set(targets)
    for leaf in ENTRY_LEAF:
        t = "loop_entry_%s" % ENTRY_LEAF[leaf]
        if t not in have:
            raise SpecError("workspace_entry.%s is not in the adapter: the loop needs tensor %s"
                            % (leaf, t))
    for b in range(cfg["core_start"], cfg["core_end"]):
        for leaf in MIXER_LEAF:
            t = "blk.%d.loop_mix_%s" % (b, MIXER_LEAF[leaf])
            if t not in have:
                raise SpecError("blk.%d is missing %s: core_steps.%d.mixer.%s is not in the adapter"
                                % (b, t, b - cfg["core_start"], leaf))
        sites = _sites_of(b, cfg, have, 4)
        for site in sites:
            for leaf in ("a", "b", "pass", "rem"):
                t = "blk.%d.lora_%s_%s" % (b, site, leaf)
                if t not in have:
                    raise SpecError("blk.%d is missing %s: the %s site must carry all four leaves"
                                    % (b, t, site))
    for b in range(cfg["core_end"], cfg["core_end"] + cfg["coda_lora_layers"]):
        sites = _sites_of(b, cfg, have, 2)
        for site in sites:
            for leaf in ("a", "b"):
                t = "blk.%d.lora_%s_%s" % (b, site, leaf)
                if t not in have:
                    raise SpecError("blk.%d is missing %s: the coda's %s site carries lora_a and lora_b"
                                    % (b, t, site))


def _sites_of(b, cfg, have, n_leaf):
    """The sites of one block, by what the file actually has: a block is GDN-shaped or
    attention-shaped, and a site that appears at all must appear complete."""
    groups = [GDN, ATTN] if n_leaf == 4 else [GDN, ATTN]
    found = []
    for site in set(SITE.values()):
        if any("blk.%d.lora_%s_%s" % (b, site, leaf) in have for leaf in ("a", "b", "pass", "rem")):
            found.append(site)
    shapes = [s for s in groups if set(s) == set(found)]
    if not shapes and found:
        raise SpecError("blk.%d's sites %s are neither the GDN set nor the attention set"
                        % (b, ",".join(sorted(found))))
    return sorted(found)


GDN = ["qkv", "ra", "rb", "gate", "up", "down"]
ATTN = ["q", "k", "v", "o", "up", "down"]


def build(adapter, sidecar_path, out, base=None, mirror=False, overrides=None,
          census=SPEC_CENSUS, quiet=False):
    p = plan(adapter, sidecar_path, base=base, overrides=overrides, census=census)
    cfg, placed = p["cfg"], p["placed"]

    kv = [list(e) for e in base.kv] if base is not None else []
    tensors = []
    if base is not None:
        trunk = base.text("general.architecture")
        if trunk not in (TRUNK_ARCH, ARCH):
            raise SpecError("%s: architecture %s is neither %s nor %s"
                            % (base.path, trunk, TRUNK_ARCH, ARCH))
        n_layer = base.scalar(trunk + ".block_count", cfg["core_end"] + cfg["coda_lora_layers"])
        if n_layer <= cfg["core_end"] + cfg["coda_lora_layers"] - 1:
            raise SpecError("%s: block_count %d has no blk.%d for the coda (the loop needs %d..%d)"
                            % (base.path, n_layer, cfg["core_end"] + cfg["coda_lora_layers"] - 1,
                               cfg["core_start"], cfg["core_end"] + cfg["coda_lora_layers"] - 1))
        if mirror and trunk != ARCH:
            for k, t, raw in base.kv:
                if k.startswith(trunk + "."):
                    alias = ARCH + k[len(trunk):]
                    if not any(e[0] == alias for e in kv):
                        kv.append([alias, t, raw])
        for n in base.names:                       # the trunk first, byte-verbatim
            tensors.append(base.tensor(n))
    for suffix in sorted(cfg["meta"]):
        kind, val, _whence = cfg["meta"][suffix]
        upsert(kv, ARCH + ".loop." + suffix, kind, val)
    upsert(kv, "general.architecture", "str", ARCH)
    if base is None:
        upsert(kv, "general.name", "str", "Qwen3.8-27B loop adapter")
        upsert(kv, "general.file_type", "u32", FILE_TYPE_ALL_F32)

    made, src_of = {}, {}
    for name, tgt, dims, size in placed:
        if tgt in made:
            raise SpecError("%s and %s both map to %s; the loop's tensor table would lose one"
                            % (src_of[tgt], name, tgt))
        made[tgt] = Tensor(tgt, dims, F32, (lambda n=name: p["st"].chunks(n)), size)
        src_of[tgt] = name
    for tgt in sorted(made, key=_order):
        tensors.append(made[tgt])
    p["tensors"] = tensors
    p["kv"] = kv
    write_gguf(out, kv, tensors, align=base.alignment if base is not None else ALIGN)
    if not quiet:
        print_report(p, out, base)
    return p


def _order(name):
    """loop.* first, then the blocks in order: the file reads like a model."""
    if name.startswith("loop_entry_"):
        return (0, 0, name)
    m = re.match(r"^blk\.(\d+)\.", name)
    return (1, int(m.group(1)), name) if m else (2, 0, name)


# -------------------------------------------------------------- the check mode

def verify(adapter, sidecar_path, out, base=None, overrides=None, census=SPEC_CENSUS, quiet=False):
    """Re-read what was written: the placement the plan demands, the metadata the
    sidecar states, and every payload byte against the checkpoint."""
    p = plan(adapter, sidecar_path, base=base, overrides=overrides, census=census)
    g = Gguf(out)
    rep = {"cfg": p["cfg"], "placed": p["placed"], "dropped": p["dropped"], "groups": p["groups"]}
    want = {tgt for _n, tgt, _d, _s in p["placed"]}
    have = set(g.names)
    if not want <= have:
        raise SpecError("%s: %d loop tensors are missing, first %s"
                        % (out, len(want - have), ", ".join(sorted(want - have)[:4])))
    loop_in_file = {n for n in have if n.startswith("loop_entry_") or ".loop_mix_" in n
                    or re.match(r"^blk\.\d+\.lora_", n)}
    if loop_in_file != want:
        raise SpecError("%s: the loop tensor set is not the plan's, extra %s"
                        % (out, ", ".join(sorted(loop_in_file - want)[:4])))
    for name, tgt, dims, size in p["placed"]:
        _n, fdims, fty, _off = g.info(tgt)
        if fty != F32 or fdims != dims:
            raise SpecError("%s: ggml type %d dims %s, want type %d dims %s (from %s)"
                            % (tgt, fty, fdims, F32, dims, name))
        if g.tensor(tgt).data() != p["st"].raw(name):
            raise SpecError("%s: the bytes do not match %s" % (tgt, name))
    for suffix, (kind, val, _whence) in sorted(p["cfg"]["meta"].items()):
        key = ARCH + ".loop." + suffix
        got = g.value(key)
        if kind == "f32":
            same = abs(got - val) < 1e-6
        elif kind == "bool":
            same = bool(got) == bool(val)
        else:
            same = got == val
        if not same:
            raise SpecError("%s: %r, the sidecar says %r" % (key, got, val))
    if g.text("general.architecture") != ARCH:
        raise SpecError("%s: architecture %s, want %s" % (out, g.text("general.architecture"), ARCH))
    rep["file"] = g
    if not quiet:
        print_report(rep, out, base)
    return rep


def print_report(rep, path, base=None):
    cfg = rep["cfg"]
    print("%s: %s -> %s" % (os.path.basename(__file__), "check" if "file" in rep else "convert", path))
    print("  n_embd %d, window blk.%d..%d, coda blk.%d..%d, T=%d, max_passes=%d, gate_slots=%d"
          % (cfg["n_embd"], cfg["core_start"], cfg["core_end"] - 1, cfg["core_end"],
             cfg["core_end"] + cfg["coda_lora_layers"] - 1, cfg["meta"]["count"][1],
             cfg["meta"]["max_passes"][1], cfg["gate_slots"]))
    for grp, n in sorted(rep["groups"].items()):
        print("  %-16s %4d tensors" % (grp, n))
    print("  loop tensors %d, dropped %d, metadata keys %d%s"
          % (len(rep["placed"]), len(rep["dropped"]), len(cfg["meta"]),
             "" if base is None else ", base %s" % base.path))
    for suffix, (kind, val, whence) in sorted(cfg["meta"].items()):
        print("    %s.loop.%-16s %-4s %s   (%s)" % (ARCH, suffix, kind, val, whence))


# ------------------------------------------------------------------------- cli

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", action="append", required=True,
                    help="ckpt_final.safetensors (repeatable for shards)")
    ap.add_argument("--sidecar", required=True, help="the adapter's ckpt_final.json")
    ap.add_argument("--out", required=True, help="the qwen35_loop GGUF to write")
    ap.add_argument("--base-gguf", help="assemble the served file: append to a copy of this trunk GGUF")
    ap.add_argument("--mirror-hparams", action="store_true",
                    help="with --base-gguf: also write the trunk's qwen35.* keys as qwen35_loop.*")
    ap.add_argument("--set", action="append", default=[], metavar="loop.KEY=VALUE",
                    help="state a knob no sidecar carries (loop.cd_omega=0.15); refuses a key the "
                         "sidecar already states, unless it agrees")
    ap.add_argument("--census", type=int, default=SPEC_CENSUS,
                    help="the tensor count SPEC 1.1 pins (0 skips the check; a small synthetic "
                         "fixture is not the real artifact)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="write, then re-read and verify")
    g.add_argument("--verify-only", action="store_true", help="verify --out, convert nothing")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _override(pairs, cfg_meta):
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SpecError("--set %r is not loop.KEY=VALUE" % pair)
        key, raw = pair.split("=", 1)
        suffix = key.strip()
        if suffix.startswith(ARCH + ".loop."):
            suffix = suffix[len(ARCH + ".loop."):]
        elif suffix.startswith("loop."):
            suffix = suffix[len("loop."):]
        known = {s: k for s, _n, k, _r in LOOP_KEYS}
        known.update({s: k for s, _n, k in OPTIONAL_KEYS})
        if suffix not in known:
            raise SpecError("--set loop.%s: no such key; this schema writes %s"
                            % (suffix, ", ".join(sorted(known))))
        if suffix in cfg_meta and str(cfg_meta[suffix][1]) != raw.strip("\"'"):
            raise SpecError("--set loop.%s=%s contradicts the sidecar's %r (%s)"
                            % (suffix, raw, cfg_meta[suffix][1], cfg_meta[suffix][2]))
        kind = known[suffix]
        if kind == "u32":
            val = int(raw)
        elif kind in ("f32", "float"):
            val = float(raw)
        elif kind == "bool":
            if raw.strip().lower() not in ("0", "1", "true", "false"):
                raise SpecError("--set loop.%s=%r is not a bool" % (suffix, raw))
            val = raw.strip().lower() in ("1", "true")
        else:
            val = raw.strip("\"'")
        out[suffix] = (kind, val)
    return out


def main(argv=None):
    a = parse_args(argv)
    base = Gguf(a.base_gguf) if a.base_gguf else None
    if a.mirror_hparams and not a.base_gguf:
        raise SpecError("--mirror-hparams needs --base-gguf: the hparams to mirror are the base's")
    with open(a.sidecar) as f:
        sidecar = json.load(f)
    seed = plan_metadata(sidecar, {})
    overrides = _override(a.set, seed["meta"])
    try:
        if a.verify_only:
            verify(a.adapter, a.sidecar, a.out, base=base, overrides=overrides,
                   census=a.census, quiet=a.quiet)
        else:
            p = build(a.adapter, a.sidecar, a.out, base=base, mirror=a.mirror_hparams,
                      overrides=overrides, census=a.census, quiet=True)
            if a.check:
                verify(a.adapter, a.sidecar, a.out, base=base, overrides=overrides,
                       census=a.census, quiet=a.quiet)
            elif not a.quiet:
                print_report(p, a.out, base)
    except SpecError as e:
        sys.stderr.write("%s: refusing: %s\n" % (os.path.basename(__file__), e))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
