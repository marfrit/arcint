#!/usr/bin/env python3
"""v3 loop adapter (ckpt_final.safetensors + ckpt_final.json) -> the loop tensors and metadata of a qwen4exp_loop GGUF.

Campaign looped-flashnext, package FX-conv. The adapter trains LoRA deltas, a
cross-pass mixer and a workspace entry on top of a frozen base; this tool puts
those tensors into the GGUF the `qwen4exp_loop` loader (package FX-core) reads,
and writes the loop's geometry as typed metadata. It reads the files it is
given, opens no network connection, starts no process, executes no model code,
and writes one file. Standard library only: no torch, no safetensors package,
no model library, and no numpy (the payloads pass through as bytes).

    tools/loop_adapter_gguf.py --adapter ckpt_final.safetensors --sidecar ckpt_final.json \
        --out loop.gguf [--base-gguf base.gguf | --base-gguf shard1.gguf --base-gguf shard2.gguf] \
        [--mode-sidecar mlx.json] [--with-mode-keys] [--mirror-hparams] [--check | --verify-only]

Naming contract (fixed with FX-core; `<sub>` is verbatim from the adapter key):

    workspace_entry.X                     -> loop.workspace_entry.X
    core_steps.{i}.mixer.X                -> blk.{core_start+i}.loop_mixer.X
    core_steps.{i}.layer.<sub>.X          -> blk.{core_start+i}.loop_lora.<sub>.X
    coda.{j}.<sub>.X                      -> blk.{core_end+j}.loop_lora.<sub>.X

with X one of lora_a, lora_b, pass_delta, rem_delta and the mixer's own leaves
(norm.weight, gamma, gamma_pass, gamma_rem, delta_kappa, dkappa_pass,
dkappa_rem, mix_a, mix_b), i<core_end-core_start and j<coda_lora_layers. The
shipped adapter (core_start 16, core_end 32, coda_lora_layers 8) therefore
lands on blk.16..blk.31 (the looped window) and blk.32..blk.39 (the coda).
`dflash_bridges.*` is not exported (operator decision 5); the loader skips
unknown loop tensors, so the nine bridges would only be dead weight (990,720
F32 params). Any other prefix fails instead of vanishing: a knob that is
silently absent is a model that silently differs.

Metadata (every value read from the sidecar, never from a code default,
operator decision 1): `general.architecture` = qwen4exp_loop and the typed keys

    <arch>.loop.{start,end,count,max_passes,entry_rank,gate_rank,mixer_rank,lora_rank,
                 lora_alpha,coda_lora_layers,cd_omega,cd_ref,hc_count}

in the style of the existing loop keys (`%s.loop.start` and friends, patch
0137). `gate_rank` is that patch's `LLM_KV_LOOP_GATE_RANK`, the key FX-graph's
loop loader reads for the workspace-entry projection; it carries the sidecar's
`entry_rank` (128 for the v3 artifact) while `entry_rank`, `mixer_rank`,
`lora_rank` and `lora_alpha` keep their own values. A file without `gate_rank`
is refused at load, so the key is written even though it duplicates a name.
`<arch>.loop.{s_hat_mode,mixer_source,loop_cd_rms_mode,
loop_cd_rms_match,max_trained_passes}` are written only with --with-mode-keys,
for the case FX-core's loader reads them; a knob neither sidecar states is an
error, not a default.

Dtype: every loop tensor keeps the adapter's F32 (v1). The payload bytes are
copied verbatim and the GGUF dims are the reversal of the file's row-major
shape, which is the GGUF convention (gguf-py's writer reverses the same way):
`workspace_entry.entry_a` is [128, 20480] in the adapter and [20480, 128] in
the GGUF, read by the graph as `x @ entry_a^T`. A source tensor that is not
F32 is refused: the v1 tensor table is F32 and widening is a later decision.
The exported part is 69,232,256 params = 264.1 MiB of F32 (measured on the
shipped header), so F16 or Q8_0 is available later without touching names.

Shapes are checked, not assumed: the adapter header's tensor set is compared
against the sidecar's `num_tensors`/`num_parameters` (863 / 70,222,976 for the
shipped v3 artifact), the window and coda indices are resolved from the tensor
names (operator decision 8), and --check re-reads the produced file and prints
the per-group counts against those numbers.

With --base-gguf the loop tensors are appended to a copy of the trunk's GGUF:
the trunk's tensors and every metadata entry are written back byte for byte.
The trunk may be a split GGUF (`split.count`/`split.no`/`split.tensors.count` metadata):
repeat --base-gguf for its shards (the contract; explicit beats guessing file
naming), or pass one split-named path and the siblings are discovered by the
canonical `%s-%05d-of-%05d.gguf` suffix. The split keys are removed from the
output; the whole tensor set must match split.tensors.count and no tensor may
appear in two shards.
(the tokenizer array included, which a numpy round trip would not survive),
only `general.architecture` moves, and the loop keys are added. Without it the
output is a standalone loop fragment: the loop tensors plus the loop metadata,
for a loader that takes the adapter as a side file (the shape patch 0105's
head-only MTP file uses).

Lineage (prior-art rule, result in the deliverable's report): this is a port,
not a new writer. The GGUF reader and writer, the Tensor/nbytes/alignment
handling and the safetensors reader are taken from tools/coder_mtp_gguf.py
(campaign mtp-head-fit), whose GGUF form is the pinned llama.cpp's; the
byte-range tensor read follows tools/fetch_safetensors_tensors.py; the arch
keys follow contrib/llama.cpp/patches/0137-inkling2-loop-cache-slots.patch.
gguf-py's GGUFWriter (tools/inkling2_dspark_to_gguf.py, patch 0163's fixture)
was not used because it re-derives tensor data through numpy and cannot copy a
multi-GB trunk's quantized tensors verbatim.
"""
import argparse
import json
import os
import re
import struct
import sys

ARCH = "qwen4exp_loop"
DROP_PREFIXES = ("dflash_bridges.",)          # operator decision 5
ALIGN = 32
CHUNK = 64 << 20
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_FIXED = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4, T_BOOL: 1,
          T_U64: 8, T_I64: 8, T_F64: 8}
_FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
        T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
# ggml type id -> (name, values a block, bytes a block)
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
F32 = 0                                        # the loop tensors' ggml type at v1
# safetensors dtype -> bytes, and the ones the v1 table accepts
ST_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2,
                  "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
ST_DTYPE_GGML = {"F32": 0, "F16": 1, "BF16": 30}
FILE_TYPE_ALL_F32 = 0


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
    """The bytes a tensor of `dims` occupies on disk (a block type's dims are its logical ones)."""
    if ty not in GGML:
        raise SpecError("ggml type %d is not known to this tool" % ty)
    _, blk, bsz = GGML[ty]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % blk:
        raise SpecError("row of %d values is not a multiple of the type's block %d" % (dims[0], blk))
    return n // blk * bsz


class Tensor:
    """A tensor as it will be written. `chunks` is a callable yielding the payload
    bytes, or the payload itself as a sequence of bytes-like objects."""

    def __init__(self, name, dims, ty, chunks, size=None):
        self.name, self.dims, self.type = name, list(dims), ty
        self.chunks = chunks if callable(chunks) else (lambda: chunks)
        self.size = nbytes(self.dims, ty) if size is None else size

    def data(self):
        return b"".join(bytes(c) for c in self.chunks())


class Gguf:
    """A GGUF file's header: the metadata as raw bytes (kept verbatim, the tokenizer included) and the tensor table."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise SpecError("%s: not a GGUF file" % path)
            self.version = _u32(f)
            if self.version < 2:
                raise SpecError("GGUF version %d" % self.version)
            n_t, n_kv = _u64(f), _u64(f)
            self.kv = []                # [key, type, raw value bytes]
            for _ in range(n_kv):
                key = _str(f)
                t = _u32(f)
                a = f.tell()
                _skip_value(f, t)
                b = f.tell()
                f.seek(a)
                self.kv.append([key, t, f.read(b - a)])
            self.infos = []             # (name, dims, type, offset)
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

    def entry(self, key):
        """(type, raw value bytes) of a metadata entry."""
        for k, t, raw in self.kv:
            if k == key:
                return t, raw
        raise SpecError("%s: no metadata key %s" % (self.path, key))

    def has(self, key):
        return any(e[0] == key for e in self.kv)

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

    def bool_value(self, key):
        for k, t, raw in self.kv:
            if k == key:
                if t != T_BOOL:
                    raise SpecError("%s is not a bool (type %d)" % (key, t))
                return bool(raw[0])
        raise SpecError("%s: no metadata key %s" % (self.path, key))

    def value(self, key):
        """The entry decoded by its type, for the check's comparison."""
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

    def params(self):
        n = 0
        for _name, dims, _ty, _off in self.infos:
            p = 1
            for d in dims:
                p *= d
            n += p
        return n


SPLIT_KEYS = ("split.count", "split.no", "split.tensors.count")


class SplitTrunk:
    """A split trunk read as one GGUF: the shards' tensor payloads in shard order,
    the metadata kept once (from the first shard) with the split keys removed.

    Upstream gguf-split merges the same way (first shard's metadata, the other
    shards' tensors in order); this is the port the tool needed. The shards may
    be given explicitly (``--base-gguf`` repeated) or, for one path, discovered
    by the ``split.no``/``split.count`` metadata and the canonical
    ``%s-%05d-of-%05d.gguf`` naming. Discovery is convenience, never the
    contract: the repeated flags make every shard explicit. A tensor that
    appears in two shards, a ``split.no`` that does not form exactly
    ``0..count-1``, a ``split.tensors.count`` that disagrees with the actual
    tensors, or an architecture that differs between shards is a refusal,
    naming the file.
    """

    def __init__(self, paths):
        self.paths = list(paths)
        self.shards = []
        try:
            for p in self.paths:
                self.shards.append(Gguf(p))
        except FileNotFoundError as e:
            raise SpecError("%s: %s" % (e.filename, e.strerror))
        self.path = ", ".join(self.paths)
        nos, counts = [], set()
        for p, g in zip(self.paths, self.shards):
            if not g.has("split.no") or not g.has("split.count"):
                raise SpecError("%s: not a split trunk (no split.no / split.count; pass the whole set as repeated --base-gguf or a split-named path)" % p)
            counts.add(g.scalar("split.count"))
            nos.append(g.scalar("split.no"))
        if len(counts) != 1:
            raise SpecError("split.count disagrees between shards: %s" % ", ".join(
                "%s=%d" % (p, g.scalar("split.count")) for p, g in zip(self.paths, self.shards)))
        count = counts.pop()
        if count != len(self.paths):
            raise SpecError("split.count %d in %s disagrees with the %d shards given"
                            % (count, self.paths[0], len(self.paths)))
        if sorted(nos) != list(range(count)):
            dup = len(nos) != len(set(nos))
            raise SpecError("split.no %s forms %s; it must be exactly 0..%d"
                            % (", ".join("%s=%d" % (p, n) for p, n in zip(self.paths, nos)),
                               "a duplicate" if dup else "a non-contiguous set",
                               count - 1))
        order = sorted(range(count), key=lambda i: self.shards[i].scalar("split.no"))
        self.paths = [self.paths[i] for i in order]
        self.shards = [self.shards[i] for i in order]
        arch = self.shards[0].text("general.architecture")
        # a non-first shard may carry only split.* keys: a real IQ3_S pair ships the whole
        # model metadata in shard 0 and the tail shard with split.no/count and
        # split.tensors.count and nothing else. Absent is fine; a different arch is a refusal.
        for p, g in zip(self.paths[1:], self.shards[1:]):
            if g.has("general.architecture") and g.text("general.architecture") != arch:
                raise SpecError("%s: architecture %s differs from %s's %s"
                                % (p, g.text("general.architecture"), self.paths[0], arch))
        aligns = {g.alignment for g in self.shards}
        if len(aligns) != 1:
            raise SpecError("shards disagree on general.alignment: %s"
                            % ", ".join("%s=%d" % (p, g.alignment) for p, g in zip(self.paths, self.shards)))
        self.alignment = aligns.pop()
        # merged metadata: the first shard's, with the split keys removed
        self.kv = [[k, t, bytes(raw)] for k, t, raw in self.shards[0].kv
                   if k not in SPLIT_KEYS]
        # the tensor set, in shard order then the file's own order; one name once
        self.infos = []
        self._owner = {}
        for shard_i, g in enumerate(self.shards):
            for name, dims, ty, off in g.infos:
                if name in self._owner:
                    raise SpecError("%s: %s appears in two shards (also in %s)"
                                    % (self.paths[shard_i], name, self.paths[self._owner[name]]))
                self._owner[name] = shard_i
                self.infos.append((name, dims, ty, off, shard_i))
        if self.shards[0].has("split.tensors.count"):
            want = self.shards[0].scalar("split.tensors.count")
            if want != len(self.infos):
                raise SpecError("%s: split.tensors.count says %d tensors, the set holds %d"
                                % (self.paths[0], want, len(self.infos)))
        else:
            raise SpecError("%s: no split.tensors.count" % self.paths[0])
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

    def bool_value(self, key):
        for k, t, raw in self.kv:
            if k == key:
                if t != T_BOOL:
                    raise SpecError("%s is not a bool (type %d)" % (key, t))
                return bool(raw[0])
        raise SpecError("%s: no metadata key %s" % (self.path, key))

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
                return i[:4]
        raise SpecError("%s: no tensor %s" % (self.path, name))

    def tensor(self, name):
        _name, dims, ty, off, shard_i = self.info(name)[0:4] + (self._owner[name],)
        g = self.shards[shard_i]
        size = nbytes(dims, ty)
        path, start = g.path, g.data_start + off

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

    def params(self):
        n = 0
        for _name, dims, _ty, _off, _i in self.infos:
            p = 1
            for d in dims:
                p *= d
            n += p
        return n


def resolve_base(paths):
    """The declared --base-gguf values -> the trunk the converter reads.

    One path with split metadata: discover the siblings from the canonical
    name and split.count. Otherwise take the paths as given; SplitTrunk
    refuses a set whose split.no/count/tensors.count disagree.
    """
    declared = list(paths)
    if len(declared) == 1:
        first = declared[0]
        try:
            g = Gguf(first)
        except FileNotFoundError as e:
            raise SpecError("%s: %s" % (e.filename, e.strerror))
        if g.has("split.count"):
            count = g.scalar("split.count")
            if count > 1:
                m = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", os.path.basename(first))
                if not m:
                    raise SpecError("%s: split trunk, but the name carries no -NNNNN-of-NNNNN suffix; repeat --base-gguf" % first)
                prefix = os.path.join(os.path.dirname(first), m.group(1))
                paths = ["%s-%05d-of-%05d.gguf" % (prefix, i + 1, count) for i in range(count)]
                for p in paths:
                    if not os.path.exists(p):
                        raise SpecError("missing shard %s" % p)
                return SplitTrunk(paths)
        return g
    return SplitTrunk(declared)


# ----------------------------------------------------------------- GGUF write


def _wstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc(key, kind, value):
    """A metadata value as (ggml type, raw bytes). `kind` is the loader's type for the key."""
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
    if kind == "str_arr":
        raw = struct.pack("<I", T_STR) + struct.pack("<Q", len(value))
        return T_ARR, raw + b"".join(_wstr(v) for v in value)
    raise SpecError("%s: no such metadata kind %r" % (key, kind))


def upsert(kv, key, kind, value):
    """Replace a metadata entry's type and value, or append it. The rest is untouched."""
    t, raw = enc(key, kind, value)
    for e in kv:
        if e[0] == key:
            e[1], e[2] = t, raw
            return
    kv.append([key, t, raw])


def write_gguf(path, kv, tensors, align=ALIGN):
    """kv: [key, type, raw]; tensors: [Tensor]. Written to path.part, then renamed."""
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
    """One or more shards, read the way tools/fetch_safetensors_tensors.py reads
    them: [u64 header_len][JSON header of header_len bytes][data], with a
    tensor's data_offsets relative to the data section. The payload stays on
    disk: `raw` and `chunks` address it by byte range.

    Validates what a header can lie about: a tensor whose byte span disagrees
    with its shape, a span that runs past the file (a truncated download), and
    a name in two shards."""

    def __init__(self, paths):
        self.t = {}                     # name -> (path, dtype, shape, abs start, size)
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


# ----------------------------------------------------------------- the naming


def map_name(key, core_start, core_end, coda_layers):
    """The adapter's key -> the GGUF's tensor name, or None for a key the contract drops."""
    for pre in DROP_PREFIXES:
        if key.startswith(pre):
            return None
    parts = key.split(".")
    if len(parts) < 2:
        raise SpecError("%s: not an adapter tensor name (no group prefix)" % key)
    group = parts[0]
    if group == "workspace_entry":
        return "loop.workspace_entry." + ".".join(parts[1:])
    if group == "core_steps":
        if not parts[1].isdigit():
            raise SpecError("%s: core_steps needs a pass index" % key)
        i = int(parts[1])
        if not 0 <= i < core_end - core_start:
            raise SpecError("%s: core_steps index %d is outside the loop window %d..%d"
                            % (key, i, core_start, core_end - 1))
        blk = core_start + i
        if parts[2] == "mixer":
            return "blk.%d.loop_mixer.%s" % (blk, ".".join(parts[3:]))
        if parts[2] == "layer":
            return "blk.%d.loop_lora.%s" % (blk, ".".join(parts[3:]))
        raise SpecError("%s: core_steps carries neither mixer nor layer" % key)
    if group == "coda":
        if not parts[1].isdigit():
            raise SpecError("%s: coda needs a layer index" % key)
        j = int(parts[1])
        if not 0 <= j < coda_layers:
            raise SpecError("%s: coda index %d is outside coda_lora_layers %d" % (key, j, coda_layers))
        return "blk.%d.loop_lora.%s" % (core_end + j, ".".join(parts[2:]))
    raise SpecError("%s: no group prefix of the contract (workspace_entry, core_steps, coda%s)"
                    % (key, "".join(", " + p.rstrip(".") for p in DROP_PREFIXES)))


def group_of(name):
    """The check's group of a GGUF tensor name."""
    if name.startswith("loop.workspace_entry."):
        return "workspace_entry"
    if ".loop_mixer." in name:
        return "loop_mixer"
    if ".loop_lora." in name:
        return "loop_lora"
    return "other"


# ---------------------------------------------------------------- sidecar knobs

# (gguf key under `<arch>.loop.`, sidecar knob names, kind)
LOOP_KEYS = [
    ("start", ("core_start",), "u32"),
    ("end", ("core_end",), "u32"),
    ("count", ("num_passes", "n_passes"), "u32"),
    ("max_passes", ("max_passes", "T_max"), "u32"),
    ("entry_rank", ("entry_rank",), "u32"),
    # The loop loader reads the projection rank as patch 0137's
    # LLM_KV_LOOP_GATE_RANK (`<arch>.loop.gate_rank`); for this adapter that is the
    # workspace entry's rank. The typed key stays, and mixer_rank/lora_rank keep
    # their own values: one sidecar knob, two names for it, no collapsing.
    ("gate_rank", ("entry_rank",), "u32"),
    ("mixer_rank", ("mixer_rank",), "u32"),
    ("lora_rank", ("lora_rank", "gate_lora_rank"), "u32"),
    ("lora_alpha", ("lora_alpha",), "f32"),
    ("coda_lora_layers", ("coda_lora_layers",), "u32"),
    ("cd_omega", ("loop_cd_omega",), "f32"),
    ("cd_ref", ("loop_cd_ref",), "str"),
    ("hc_count", ("hc_count",), "u32"),
]
# only with --with-mode-keys: the loop loader may or may not read these
MODE_KEYS = [
    ("s_hat_mode", ("s_hat_mode",), "str"),
    ("mixer_source", ("mixer_source",), "str"),
    ("loop_cd_rms_mode", ("loop_cd_rms_mode",), "str"),
    ("loop_cd_rms_match", ("loop_cd_rms_match",), "bool"),
    ("max_trained_passes", ("max_trained_passes",), "u32"),
]


def knob(sidecar, mode, names):
    """A knob's value, from the primary sidecar's loop_config, then its top level,
    then the mode sidecar. Never from a default (operator decision 1)."""
    for src, label in ((sidecar.get("loop_config"), "loop_config"),
                       (sidecar, "top level"),
                       (mode.get("loop_config") if mode else None, "mode loop_config"),
                       (mode, "mode top level")):
        if not isinstance(src, dict):
            continue
        for n in names:
            if n in src:
                return src[n], "%s.%s" % (label, n)
    raise SpecError("no sidecar states %s; the tool has no default for it" % " or ".join(names))


def loop_config(sidecar, mode, keys=LOOP_KEYS):
    """{gguf suffix: (kind, value, whence)} of the loop metadata."""
    out = {}
    for suffix, names, kind in keys:
        val, whence = knob(sidecar, mode, names)
        if kind == "u32" and isinstance(val, float) and val.is_integer():
            val = int(val)
        out[suffix] = (kind, val, whence)
    return out


# ------------------------------------------------------------------- building


def build(adapter, sidecar_path, out, mode_sidecar=None, base=None, mode_keys=False,
          mirror=False):
    with open(sidecar_path) as f:
        sidecar = json.load(f)
    mode = None
    if mode_sidecar:
        with open(mode_sidecar) as f:
            mode = json.load(f)
    keys = list(LOOP_KEYS) + (list(MODE_KEYS) if mode_keys else [])
    cfg = loop_config(sidecar, mode, keys)
    core_start = cfg["start"][1]
    core_end = cfg["end"][1]
    coda_layers = cfg["coda_lora_layers"][1]
    if not (0 < core_start < core_end):
        raise SpecError("core_start %r / core_end %r is not a window" % (core_start, core_end))
    if not 0 < coda_layers:
        raise SpecError("coda_lora_layers %r is not a count" % coda_layers)

    st = Safetensors(adapter if isinstance(adapter, list) else [adapter])
    placed, dropped = [], []
    for name in st.names():
        tgt = map_name(name, core_start, core_end, coda_layers)
        if tgt is None:
            dropped.append(name)
            continue
        _p, dt, shape, _start, size = st.t[name]
        if ST_DTYPE_GGML.get(dt) != F32:      # the accepted source dtypes, in one table
            raise SpecError("%s is %s; the v1 loop tensor table is F32" % (name, dt))
        placed.append((name, tgt, list(reversed(shape)), size))
    if not placed:
        raise SpecError("%s carries no loop tensors (workspace_entry, core_steps, coda)"
                        % ", ".join(adapter if isinstance(adapter, list) else [adapter]))

    # the window and the coda's layers are resolved from the names (decision 8),
    # then cross-checked against the sidecar's counts
    core_idx, coda_idx, mixer_idx = set(), set(), set()
    for name, tgt, _dims, _size in placed:
        p = tgt.split(".")
        if p[0] == "blk":
            b = int(p[1])
            if ".loop_lora." in tgt:
                (core_idx if b < core_end else coda_idx).add(b)
            else:
                mixer_idx.add(b)
    if core_idx != set(range(core_start, core_end)):
        raise SpecError("the names give core layers %s, the sidecar window is %d..%d"
                        % (_span(core_idx), core_start, core_end - 1))
    if mixer_idx and mixer_idx != set(range(core_start, core_end)):
        raise SpecError("the mixers sit on %s, the window is %d..%d"
                        % (_span(mixer_idx), core_start, core_end - 1))
    if coda_idx != set(range(core_end, core_end + coda_layers)):
        raise SpecError("the names give coda layers %s, coda_lora_layers %d says %d..%d"
                        % (_span(coda_idx), coda_layers, core_end, core_end + coda_layers - 1))
    mixer_rank, entry_rank = cfg["mixer_rank"][1], cfg["entry_rank"][1]
    for _name, tgt, dims, _size in placed:
        if tgt.endswith(".mix_a") and dims[-1] != mixer_rank:
            raise SpecError("%s: rank %d, the sidecar's mixer_rank is %d" % (tgt, dims[-1], mixer_rank))
        if tgt.endswith(".entry_a") and dims[-1] != entry_rank:
            raise SpecError("%s: rank %d, the sidecar's entry_rank is %d" % (tgt, dims[-1], entry_rank))

    kv = [list(e) for e in base.kv] if base is not None else []
    tensors = []
    if base is not None:
        trunk_arch = base.text("general.architecture")
        if trunk_arch not in ("qwen4exp", ARCH):
            raise SpecError("%s: architecture %s is not qwen4exp; the loop window of this contract is Flash-Next's"
                            % (base.path, trunk_arch))
        n_layer = base.scalar(trunk_arch + ".block_count", core_end + coda_layers)
        if n_layer <= core_end + coda_layers - 1:
            raise SpecError("%s: block_count %d has no blk.%d for the coda (the loop needs %d..%d)"
                            % (base.path, n_layer, core_end + coda_layers - 1, core_start,
                               core_end + coda_layers - 1))
        # The loader reads its hparams under its own arch prefix, and a trunk converted
        # without the mirror keeps qwen4exp.context_length: the real IQ3_S trunk then came
        # up as "key not found in model: qwen4exp_loop.context_length". So the alias copy is
        # the default whenever the trunk prefix differs from the loop arch; --mirror-hparams
        # forces it, --no-mirror-hparams writes the pass-through bytes on purpose.
        want_mirror = mirror if mirror is not None else trunk_arch != ARCH
        if want_mirror:
            for k, t, raw in base.kv:
                if k.startswith(trunk_arch + "."):
                    alias = ARCH + k[len(trunk_arch):]
                    if not any(e[0] == alias for e in kv):
                        kv.append([alias, t, raw])
        for n in base.names:                       # the trunk first, verbatim
            tensors.append(base.tensor(n))
        upsert(kv, "general.architecture", "str", ARCH)
    else:
        upsert(kv, "general.architecture", "str", ARCH)
        upsert(kv, "general.name", "str", "Qwen4exp loop adapter v3")
        upsert(kv, "general.file_type", "u32", FILE_TYPE_ALL_F32)

    def chunks(src):
        return lambda: st.chunks(src)

    made, src_of = {}, {}
    for name, tgt, dims, size in placed:
        if tgt in made:                       # two adapter keys, one graph tensor
            raise SpecError("%s and %s both map to %s; the loop's tensor table would lose one"
                            % (src_of[tgt], name, tgt))
        made[tgt] = Tensor(tgt, dims, F32, chunks(name), size)
        src_of[tgt] = name
    for tgt in sorted(made, key=_order):
        tensors.append(made[tgt])
    for suffix in cfg:
        upsert(kv, ARCH + ".loop." + suffix, cfg[suffix][0], cfg[suffix][1])
    write_gguf(out, kv, tensors, align=base.alignment if base is not None else ALIGN)
    return {"cfg": cfg, "placed": placed, "dropped": dropped, "st": st, "sidecar": sidecar}


def _order(name):
    """loop.* first, then the blocks in order: the file reads like a model."""
    p = name.split(".")
    return (int(p[1]) if p[0] == "blk" else -1, name)


def _span(idx):
    if not idx:
        return "nothing"
    lo, hi = min(idx), max(idx)
    return "%d" % lo if lo == hi else "%d..%d (%d of %d)" % (lo, hi, len(idx), hi - lo + 1)


# -------------------------------------------------------------- the check mode


def verify(adapter, sidecar_path, out, mode_sidecar=None, quiet=False):
    """Re-read the produced file and count it against the adapter's header and the
    sidecar's numbers. Returns the report; a disagreement is a SpecError."""
    st = Safetensors(adapter if isinstance(adapter, list) else [adapter])
    with open(sidecar_path) as f:
        sidecar = json.load(f)
    mode = None
    if mode_sidecar:
        with open(mode_sidecar) as f:
            mode = json.load(f)
    cfg = loop_config(sidecar, mode, LOOP_KEYS)
    core_start, core_end = cfg["start"][1], cfg["end"][1]
    coda_layers = cfg["coda_lora_layers"][1]

    want_n = sidecar.get("num_tensors")
    want_p = sidecar.get("num_parameters")
    ad_n = len(st.t)
    ad_p = sum(prod(v[2]) for v in st.t.values())
    if want_n is not None and want_n != ad_n:
        raise SpecError("the sidecar states num_tensors %s, the adapter header has %d" % (want_n, ad_n))
    if want_p is not None and want_p != ad_p:
        raise SpecError("the sidecar states num_parameters %s, the adapter header has %d" % (want_p, ad_p))

    exp_groups = {}
    exp_tensors, exp_params = 0, 0
    exp_names = set()
    dropped, drop_params = [], 0
    for name in st.names():
        tgt = map_name(name, core_start, core_end, coda_layers)
        if tgt is None:
            dropped.append(name)
            drop_params += prod(st.t[name][2])
            continue
        g = group_of(tgt)
        if g == "loop_lora":
            g += ".core" if int(tgt.split(".")[1]) < core_end else ".coda"
        exp_groups[g] = exp_groups.get(g, 0) + 1
        exp_tensors += 1
        exp_params += prod(st.t[name][2])
        exp_names.add(tgt)

    g = Gguf(out)
    if g.text("general.architecture") != ARCH:
        raise SpecError("%s: general.architecture is %s, not %s"
                        % (out, g.text("general.architecture"), ARCH))
    file_loop, file_loop_params, groups, extras = 0, 0, {}, []
    for name, dims, ty, _off in g.infos:
        grp = group_of(name)
        if grp == "other":
            extras.append(name)
            continue
        if ty != F32:
            raise SpecError("%s: %s is %s, the loop table is F32" % (out, name, GGML[ty][0]))
        if grp == "loop_lora":
            grp += ".core" if int(name.split(".")[1]) < core_end else ".coda"
        groups[grp] = groups.get(grp, 0) + 1
        file_loop += 1
        file_loop_params += prod(dims)
    if set(g.names) - set(extras) != exp_names:
        miss = sorted(exp_names - set(g.names))
        extra = sorted(set(n for n in g.names if group_of(n) != "other") - exp_names)
        raise SpecError("%s: the loop tensors differ from the adapter's; missing %s, unexpected %s"
                        % (out, ", ".join(miss[:3]) or "none", ", ".join(extra[:3]) or "none"))
    if file_loop != exp_tensors or file_loop_params != exp_params:
        raise SpecError("%s: %d tensors / %d params, expected %d / %d"
                        % (out, file_loop, file_loop_params, exp_tensors, exp_params))
    if groups != exp_groups:
        raise SpecError("%s: groups %s, expected %s" % (out, groups, exp_groups))

    meta_ok, mismatch = True, []
    for suffix, _names, kind in LOOP_KEYS:
        key = ARCH + ".loop." + suffix
        if not g.has(key):
            mismatch.append("%s is absent" % key)
            continue
        if g.entry(key)[0] != enc(key, kind, cfg[suffix][1])[0]:
            mismatch.append("%s has the wrong type" % key)
        want = cfg[suffix][1]
        got = g.value(key)
        same = abs(got - want) < 1e-6 if isinstance(want, (int, float)) and not isinstance(want, bool) \
            else got == want
        if not same:
            mismatch.append("%s is %r, the sidecar states %r" % (key, got, want))
    if mismatch:
        raise SpecError("; ".join(mismatch))
    written = [k for k, _t, _r in g.kv if k.startswith(ARCH + ".loop.")]
    extra_keys = sorted(set(written) - set(ARCH + ".loop." + s for s, _n, _k in LOOP_KEYS))

    ranks = {s: g.value(ARCH + ".loop." + s) for s in
             ("gate_rank", "entry_rank", "mixer_rank", "lora_rank", "lora_alpha")}
    rep = {"adapter_tensors": ad_n, "adapter_params": ad_p,
           "sidecar_tensors": want_n, "sidecar_params": want_p,
           "dropped_tensors": len(dropped), "dropped_params": drop_params,
           "exported_tensors": exp_tensors, "exported_params": exp_params,
           "file_tensors": len(g.names), "file_params": g.params(),
           "file_loop_tensors": file_loop, "file_loop_params": file_loop_params,
           "groups": groups, "metadata_ok": meta_ok, "extra_keys": extra_keys,
           "ranks": ranks, "path": out}
    if not quiet:
        print(rep)
    return rep


def print_report(rep, out):
    f = lambda n: "{:,}".format(n)  # noqa: E731
    print("adapter  %d tensors, %s params   sidecar: %s / %s   OK"
          % (rep["adapter_tensors"], f(rep["adapter_params"]),
             f(rep["sidecar_tensors"]) if rep["sidecar_tensors"] is not None else "-",
             f(rep["sidecar_params"]) if rep["sidecar_params"] is not None else "-"))
    print("dropped  dflash_bridges.*: %d tensors, %s params (operator decision 5)"
          % (rep["dropped_tensors"], f(rep["dropped_params"])))
    for grp in ("workspace_entry", "loop_mixer", "loop_lora.core", "loop_lora.coda"):
        print("exported %-15s %4d tensors" % (grp + ".*", rep["groups"].get(grp, 0)))
    print("         %-15s %4d tensors, %s params, %s B of F32 (%.1f MiB)"
          % ("total", rep["exported_tensors"], f(rep["exported_params"]),
             f(rep["exported_params"] * 4), rep["exported_params"] * 4 / 2 ** 20))
    print("file     %s: %d tensors (%d of them loop), %s params"
          % (out, rep["file_tensors"], rep["file_loop_tensors"], f(rep["file_params"])))
    print("metadata general.architecture = %s, %d loop keys OK" % (ARCH, len(LOOP_KEYS)))
    r = rep["ranks"]
    print("ranks    gate_rank %s = entry_rank %s, mixer_rank %s, lora_rank %s, lora_alpha %s"
          % (r["gate_rank"], r["entry_rank"], r["mixer_rank"], r["lora_rank"], r["lora_alpha"]))
    if r["entry_rank"] != r["mixer_rank"]:
        print("         note: %s.loop.gate_rank is one key for both projections, so a loader "
              "that\n         sizes the mixer by gate_rank needs %s.loop.mixer_rank as well "
              "(here %d != %d)" % (ARCH, ARCH, r["mixer_rank"], r["entry_rank"]))
    if rep["extra_keys"]:
        print("         written beyond the fixed keys: %s" % ", ".join(rep["extra_keys"]))
    print("CHECK OK")


# ------------------------------------------------------------------------- cli


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", action="append", required=True,
                    help="the adapter's *.safetensors; repeat for shards")
    ap.add_argument("--sidecar", required=True, help="the adapter's *.json (ckpt_final.json)")
    ap.add_argument("--mode-sidecar", help="a second metadata file for the mode keys (the mlx sidecar)")
    ap.add_argument("--out", required=True, help="the loop GGUF to write")
    ap.add_argument("--base-gguf", action="append",
                    help="append to a copy of this trunk GGUF instead of a standalone fragment; "
                         "repeat for the shards of a split trunk (or pass one split-named path and the "
                         "siblings are discovered by the split.count metadata)")
    ap.add_argument("--with-mode-keys", action="store_true",
                    help="also write the mode keys FX-core may read (s_hat_mode, mixer_source, "
                         "loop_cd_rms_mode, loop_cd_rms_match, max_trained_passes)")
    ap.add_argument("--mirror-hparams", action="store_true", default=None,
                    help="copy the trunk's hparams under the loop arch's prefix (the default "
                         "when the trunk is qwen4exp-shaped; a file without it does not load)")
    ap.add_argument("--no-mirror-hparams", dest="mirror_hparams", action="store_false",
                    help="write the trunk's metadata as it is, no %s aliases" % ARCH)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="re-read the written file and verify its counts")
    g.add_argument("--verify-only", action="store_true", help="verify --out, convert nothing")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    base_declared = a.base_gguf or []
    if os.path.abspath(a.out) in {os.path.abspath(p) for p in base_declared + [a.sidecar] + a.adapter}:
        raise SpecError("--out must not name an input")
    if a.verify_only:
        if not os.path.exists(a.out):
            raise SpecError("--verify-only: %s does not exist" % a.out)
        rep = verify(a.adapter, a.sidecar, a.out, a.mode_sidecar, quiet=True)
        print_report(rep, a.out)
        return 0
    src = resolve_base(base_declared) if base_declared else None
    if src is not None and hasattr(src, "paths") and os.path.abspath(a.out) in {os.path.abspath(p) for p in src.paths}:
        raise SpecError("--out must not name an input")
    built = build(a.adapter, a.sidecar, a.out, mode_sidecar=a.mode_sidecar, base=src,
                  mode_keys=a.with_mode_keys, mirror=a.mirror_hparams)
    if not a.quiet:
        cfg, st = built["cfg"], built["st"]
        keep = sum(prod(st.t[n][2]) for n, _t, _d, _s in built["placed"])
        drop = sum(prod(st.t[n][2]) for n in built["dropped"])
        print("%s: %d loop tensors, %s params, F32" % (a.out, len(built["placed"]), f"{keep:,}"))
        print("        dropped %d tensors / %s params (%s)" % (len(built["dropped"]), f"{drop:,}",
                                                              ", ".join(DROP_PREFIXES)))
        print("        window blk.%d..blk.%d, coda blk.%d..blk.%d, %d passes (max %d)"
              % (cfg["start"][1], cfg["end"][1] - 1, cfg["end"][1],
                 cfg["end"][1] + cfg["coda_lora_layers"][1] - 1, cfg["count"][1],
                 cfg["max_passes"][1]))
        print("        ranks gate=%d entry=%d mixer=%d lora=%d, alpha %g"
              % (cfg["gate_rank"][1], cfg["entry_rank"][1], cfg["mixer_rank"][1],
                 cfg["lora_rank"][1], cfg["lora_alpha"][1]))
        print("        cd_ref %s (from %s), cd_omega %g, hc_count %d, coda_lora_layers %d"
              % (cfg["cd_ref"][1], cfg["cd_ref"][2], cfg["cd_omega"][1], cfg["hc_count"][1],
                 cfg["coda_lora_layers"][1]))
    if a.check:
        print_report(verify(a.adapter, a.sidecar, a.out, a.mode_sidecar, quiet=True), a.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SpecError as e:
        print("refused: %s" % e, file=sys.stderr)
        sys.exit(2)
