#!/usr/bin/env python3
"""tools/loop_adapter_gguf.py, device-free, on a synthetic v3 loop adapter.

Package FX-conv (campaign looped-flashnext). The converter turns an adapter
checkpoint (`ckpt_final.safetensors` + `ckpt_final.json`) into the loop tensors
and metadata of a `qwen4exp_loop` GGUF. The real adapter is not read here (its
download is a gate, untrusted-model rule), so the checkpoint is fabricated: the
863 tensor names and shapes of the shipped header, random F32 payloads, and a
sidecar with the shipped `loop_config`. The exactness of that fabrication is
itself a test: set `LOOP_ADAPTER_REF_HEADER` to the header JSON and the cell
compares every name, shape and dtype against it.

What is asserted, and the mutation that turns each case red:

 1. The fabricated checkpoint is the shipped one (863 tensors, 70,222,976
    params, names/shapes/dtypes equal to the reference header when given).
    Mutation: the layer-type rule (a self-attn step named linear_attn) -> the
    converter maps a name the loader has no slot for.
 2. Round trip of every tensor: name, dims (the GGUF reversal of the
    HF shape), type F32, and the payload bytes equal to the source.
    Mutation: dims not reversed -> the file loads with transposed weights.
 3. The naming contract: `workspace_entry.X` -> `loop.workspace_entry.X`,
    `core_steps.{i}.mixer.X` -> `blk.{16+i}.loop_mixer.X`,
    `core_steps.{i}.layer.<sub>.X` -> `blk.{16+i}.loop_lora.<sub>.X`,
    `coda.{j}.<sub>.X` -> `blk.{32+j}.loop_lora.<sub>.X`; the +-1 layer
    mapping at both ends (`core_steps.0` -> `blk.16`, `coda.7` -> `blk.39`).
    Mutation: `core_start` read as a block index -> `blk.0.loop_mixer`.
 4. `dflash_bridges.*` is dropped (operator decision 5) and nothing else is.
    Mutation: the drop prefix removed -> 863 tensors exported, the loader
    meets names it has no slot for.
 5. The metadata: 13 typed keys with the sidecar's values, read back with our
    own reader; `general.architecture` is `qwen4exp_loop`; `gate_rank` (patch
    0137's key, the one FX-graph's loader reads) carries the entry rank while
    `entry_rank`, `mixer_rank` and `lora_rank` keep their own values; the mode
    keys are absent unless asked for, and when asked for they come from the
    sidecar. Mutation: `lora_alpha` written as a uint32 -> the loader reads 0;
    `gate_rank` dropped -> every converted file is refused at load (defect D1).
 6. Every knob comes from the sidecar, never from a default: a sidecar with
    different numbers moves the metadata and the mapping; a sidecar that
    lacks a knob fails, and a `loop_cd_ref` neither sidecar states fails.
    Mutation: a code default for `mixer_rank` -> the file of the v4 recipe.
 7. `--check` counts: 863 tensors / 70,222,976 params in the adapter,
    854 / 69,232,256 exported, the per-group counts, and a loud failure when
    the sidecar disagrees with the header or the written file is edited.
    Mutation: the count comparison dropped -> a silently short file loads.
 8. A sidecar that disagrees with the header, a truncated adapter, and a shape
    that disagrees with its own byte span are all refused.
    Mutation: only `num_tensors` checked -> params of a cut file pass.
 9. Base mode: the trunk's tensors and tokenizer survive byte for byte, the
    arch moves to `qwen4exp_loop`, the loop keys are added, and a trunk whose
    block_count does not reach blk.39 is refused.
    Mutation: the block_count guard removed -> a file that fails at load.
10. A tensor of a dtype the loader has no table for (BF16) is refused.
    Mutation: pass-through of any dtype -> an F32 graph reads BF16 bytes.
"""
import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "lag", os.path.join(HERE, "..", "..", "tools", "loop_adapter_gguf.py"))
lag = importlib.util.module_from_spec(spec)
sys.modules["lag"] = lag
spec.loader.exec_module(lag)

# the shipped geometry (SPEC-looped-flashnext section 1, measured-here)
HIDDEN = 2560
HC = 4
HC_HIDDEN = HC * HIDDEN                 # 10240
RANK = 16                                # lora_rank
ENTRY_RANK = 128
MIXER_RANK = 128
CORE_START, CORE_END = 16, 32
CODA_LORA_LAYERS = 8
MAX_PASSES = 8
MAX_EXTRA = MAX_PASSES - 1               # the gate arrays' first axis
N_EXPERTS = 512
MOE_FF = 640
KEY_DIM, VALUE_DIM, CONV_DIM = 2048, 6144, 10240
Q_DIM = 2 * 6144                         # gated Q
KV_DIM = 512
HEAD_SCALARS = 48                        # in_proj_a/in_proj_b emit one per value head
FULL_ATTN_INTERVAL = 4

SIDECAR = {
    "version": 3,
    "step": 24,
    "T_max": 9,
    "num_tensors": 863,
    "num_parameters": 70222976,
    "loop_config": {
        "mode": "gated_workspace",
        "core_start": CORE_START,
        "core_end": CORE_END,
        "num_passes": 2,
        "max_passes": MAX_PASSES,
        "max_trained_passes": 9,
        "hc_count": HC,
        "hidden_size": HIDDEN,
        "entry_rank": ENTRY_RANK,
        "mixer_rank": MIXER_RANK,
        "lora_rank": RANK,
        "lora_alpha": 32.0,
        "coda_lora_rank": RANK,
        "coda_lora_layers": CODA_LORA_LAYERS,
        "lora_moe_router": True,
        "router_lora_rank": RANK,
        "coda_router_lora_rank": RANK,
        "per_pass_conditioning": True,
        "loop_cd_omega": 0.0,
        "loop_cd_ref": "prev",
    },
    "recipe": "continual_merged_adapter_v3.1",
}
MODE_SIDECAR = {
    "format": "mlx_serve_looped_qwen4_exp_v1",
    "num_passes": 2,
    "core_start": CORE_START,
    "core_end": CORE_END,
    "hc_count": HC,
    "hidden_size": HIDDEN,
    "mixer_layers": list(range(CORE_START, CORE_END)),
    "mixer_source": "core_exit",
    "s_hat_mode": "mul_ref_rms",
    "delta_rms_match": False,
    "max_trained_passes": 9,
    "coda_lora_layers": CODA_LORA_LAYERS,
    "gate_lora_rank": RANK,
    "coda_gate_lora_rank": RANK,
    "loop_cd_omega": 0.0,
    "loop_cd_ref": "first",
    "loop_cd_rms_mode": "global",
    "loop_cd_rms_match": True,
    "has_dflash_bridges": True,
    "dtype": "bfloat16",
    "tensor_count": 515,
}


def is_full_attn(global_layer):
    """Flash-Next's rule (qwen4_exp_mlx.py:184): full attention every 4th layer."""
    return (global_layer + 1) % FULL_ATTN_INTERVAL == 0


def attn_subpaths(global_layer):
    """{'<attn block>.<proj>': (in_features, out_features)} of one layer's attention."""
    if is_full_attn(global_layer):
        return {"self_attn.q_proj": (HIDDEN, Q_DIM), "self_attn.k_proj": (HIDDEN, KV_DIM),
                "self_attn.v_proj": (HIDDEN, KV_DIM), "self_attn.o_proj": (VALUE_DIM, HIDDEN)}
    return {"linear_attn.in_proj_qkv": (HIDDEN, CONV_DIM),
            "linear_attn.in_proj_a": (HIDDEN, HEAD_SCALARS),
            "linear_attn.in_proj_b": (HIDDEN, HEAD_SCALARS),
            "linear_attn.in_proj_z": (HIDDEN, VALUE_DIM),
            "linear_attn.out_proj": (VALUE_DIM, HIDDEN)}


def mlp_subpaths():
    return {"gate": (HIDDEN, N_EXPERTS), "shared_expert.gate_proj": (HIDDEN, MOE_FF),
            "shared_expert.up_proj": (HIDDEN, MOE_FF), "shared_expert.down_proj": (MOE_FF, HIDDEN)}


def adapter_spec():
    """{name: (dtype, shape)} of the shipped v3 adapter, in the file's key order."""
    t = {}
    gates = (MAX_EXTRA, HC_HIDDEN)
    for leaf, base in (("norm_s", HC_HIDDEN), ("norm_a", HC_HIDDEN)):
        t[f"workspace_entry.{leaf}.weight"] = ("F32", (HC_HIDDEN,))
    for stem in ("g_state", "g_mix"):
        t[f"workspace_entry.{stem}_base"] = ("F32", (HC_HIDDEN,))
        for suf in ("pass", "rem"):
            t[f"workspace_entry.{stem}_{suf}"] = ("F32", gates)
    t["workspace_entry.entry_a"] = ("F32", (ENTRY_RANK, 2 * HC_HIDDEN))
    t["workspace_entry.entry_b"] = ("F32", (HC_HIDDEN, ENTRY_RANK))
    for i in range(CORE_END - CORE_START):
        g = CORE_START + i
        t[f"core_steps.{i}.mixer.norm.weight"] = ("F32", (HC_HIDDEN,))
        for stem, flat in (("gamma", "gamma"), ("delta_kappa", "dkappa")):
            t[f"core_steps.{i}.mixer.{stem}"] = ("F32", (HC_HIDDEN,))
            for suf in ("pass", "rem"):
                t[f"core_steps.{i}.mixer.{flat}_{suf}"] = ("F32", gates)
        t[f"core_steps.{i}.mixer.mix_a"] = ("F32", (MIXER_RANK, HC_HIDDEN))
        t[f"core_steps.{i}.mixer.mix_b"] = ("F32", (HC_HIDDEN, MIXER_RANK))
        subs = dict(attn_subpaths(g))
        subs.update({"mlp." + k: v for k, v in mlp_subpaths().items()})
        for sub, (fin, fout) in subs.items():
            p = f"core_steps.{i}.layer.{sub}."
            t[p + "lora_a"] = ("F32", (RANK, fin))
            t[p + "lora_b"] = ("F32", (fout, RANK))
            t[p + "pass_delta"] = ("F32", (MAX_EXTRA, RANK))
            t[p + "rem_delta"] = ("F32", (MAX_EXTRA, RANK))
    for j in range(CODA_LORA_LAYERS):
        g = CORE_END + j
        subs = dict(attn_subpaths(g))
        subs.update({"mlp." + k: v for k, v in mlp_subpaths().items()})
        for sub, (fin, fout) in subs.items():
            p = f"coda.{j}.{sub}."
            t[p + "lora_a"] = ("F32", (RANK, fin))
            t[p + "lora_b"] = ("F32", (fout, RANK))
    for tap in (25, 35, 45):
        t[f"dflash_bridges.layer_{tap}.norm.weight"] = ("F32", (HIDDEN,))
        t[f"dflash_bridges.layer_{tap}.proj_a"] = ("F32", (64, HIDDEN))
        t[f"dflash_bridges.layer_{tap}.proj_b"] = ("F32", (HIDDEN, 64))
    return t


def params_of(spec):
    return sum(_prod(sh) for _dt, sh in spec.values())


def _prod(s):
    n = 1
    for d in s:
        n *= d
    return n


def write_safetensors(path, spec, seed=20261205, span=None):
    """A plain safetensors file: [u64 len][header][data]. Deterministic payloads.
    `span` names a tensor whose byte span is written differently from its shape."""
    header, blobs, off = {}, [], 0
    for name, (dt, shape) in spec.items():
        nb = _prod(shape) * lag.ST_DTYPE_BYTES[dt]
        if span and name in span:
            nb = span[name]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        blobs.append(payload(name, nb, seed))
        off += nb
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((-len(hj)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)
    return off


def payload(name, nbytes, seed):
    """Pseudo-random F32 bytes, reproducible from the tensor's name (no numpy):
    a 4 KiB table of values, tiled to the tensor's byte length."""
    h = seed
    for ch in name.encode("utf-8"):
        h = (h * 1000003 + ch) & 0xFFFFFFFF
    table = bytearray()
    while len(table) < 4096:
        h = (h * 1103515245 + 12345) & 0x7FFFFFFF
        table += struct.pack("<f", (h % 2000) / 500.0 - 2.0)
    out = bytearray()
    while len(out) < nbytes:
        out += table
    return bytes(out[:nbytes])


class Temp(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.d = self._dir.name
        self.addCleanup(self._dir.cleanup)

    def p(self, name):
        return os.path.join(self.d, name)

    def make_adapter(self, spec=None, sidecar=None, mode_sidecar=None, drop=(), shapes=None,
                     dtypes=None, span=None, set_counts=False):
        sp = dict(adapter_spec()) if spec is None else dict(spec)
        for n in drop:
            sp.pop(n)
        for n, sh in (shapes or {}).items():
            sp[n] = (sp[n][0], sh)
        for n, dt in (dtypes or {}).items():
            sp[n] = (dt, sp[n][1])
        path = self.p("ckpt_final.safetensors")
        write_safetensors(path, sp, span=span)
        side = dict(SIDECAR) if sidecar is None else dict(sidecar)
        if sidecar is None or set_counts:
            side["num_tensors"] = len(sp)
            side["num_parameters"] = params_of(sp)
        spath = self.p("ckpt_final.json")
        with open(spath, "w") as f:
            json.dump(side, f)
        mpath = None
        if mode_sidecar is not False:
            mpath = self.p("mlx.json")
            with open(mpath, "w") as f:
                json.dump(MODE_SIDECAR if mode_sidecar is None else mode_sidecar, f)
        return path, spath, mpath, sp

    def convert(self, out="loop.gguf", argv_extra=(), **kw):
        a, s, m, sp = self.make_adapter(**kw)
        self.a, self.s, self.m, self.sp = a, s, m, sp
        argv = ["--adapter", a, "--sidecar", s, "--out", self.p(out)] + list(argv_extra)
        if m:
            argv += ["--mode-sidecar", m]
        rc = lag.main(argv)
        self.assertEqual(rc, 0, "main returned %r" % rc)
        return self.p(out), sp


class TestSyntheticCheckpoint(Temp):
    def test_it_is_the_shipped_adapter(self):
        """(1) 863 tensors, 70,222,976 params, and the shipped header cell for cell."""
        sp = adapter_spec()
        self.assertEqual(len(sp), 863)
        self.assertEqual(params_of(sp), 70222976)
        self.assertEqual(len(set(sp)), len(sp))
        ref = os.environ.get("LOOP_ADAPTER_REF_HEADER")
        if not ref:
            self.skipTest("LOOP_ADAPTER_REF_HEADER not set: the fabricated names and "
                          "shapes are not compared against the shipped header")
        with open(ref) as f:
            h = json.load(f)
        self.assertEqual(sorted(h), sorted(sp))
        for k, v in h.items():
            dt, shape = sp[k]
            self.assertEqual(v["dtype"], dt, k)
            self.assertEqual(list(v["shape"]), list(shape), k)

    def test_layer_types_match_the_reference_rule(self):
        """(1) 12 GDN + 4 QSA over the core, 6 GDN + 2 QSA over the coda."""
        core = [i for i in range(CORE_END - CORE_START) if is_full_attn(CORE_START + i)]
        coda = [j for j in range(CODA_LORA_LAYERS) if is_full_attn(CORE_END + j)]
        self.assertEqual(core, [3, 7, 11, 15])
        self.assertEqual(coda, [3, 7])


class TestRoundTrip(Temp):
    def test_names_dims_types_and_bytes(self):
        """(2) every exported tensor reads back with the reversed dims, F32, equal bytes."""
        out, sp = self.convert()
        g = lag.Gguf(out)
        want = {lag.map_name(n, CORE_START, CORE_END, CODA_LORA_LAYERS)
                for n in sp if not n.startswith("dflash_bridges.")}
        self.assertEqual(set(g.names), want)
        src = lag.Safetensors([self.a])
        for name, st_name in ((lag.map_name(n, CORE_START, CORE_END, CODA_LORA_LAYERS), n)
                              for n in sp if not n.startswith("dflash_bridges.")):
            _p, dt, shape, start, size = src.t[st_name]
            self.assertEqual(dt, "F32")
            _n, dims, ty, _off = g.info(name)
            self.assertEqual(dims, list(reversed(shape)), name)
            self.assertEqual(ty, lag.F32, name)          # the ggml tensor type, not a metadata type
            self.assertEqual(g.tensor(name).data(), src.raw(st_name), name)

    def test_dflash_bridges_are_dropped(self):
        """(3, 4) the nine bridges are not exported; no other tensor is lost."""
        out, sp = self.convert()
        g = lag.Gguf(out)
        self.assertEqual(len(g.names), len(sp) - 9)
        self.assertFalse([n for n in g.names if "dflash" in n or "bridge" in n])
        self.assertFalse([n for n in g.names if not (n.startswith("loop.") or ".loop_" in n)])

    def test_layer_mapping_at_both_ends(self):
        """(3) core_steps.0 -> blk.16, core_steps.15 -> blk.31, coda.0 -> blk.32, coda.7 -> blk.39."""
        out, _sp = self.convert()
        g = lag.Gguf(out)
        have = set(g.names)
        for st, want in (("core_steps.0.mixer.mix_a", "blk.16.loop_mixer.mix_a"),
                         ("core_steps.15.mixer.norm.weight", "blk.31.loop_mixer.norm.weight"),
                         ("core_steps.0.layer.mlp.gate.lora_a", "blk.16.loop_lora.mlp.gate.lora_a"),
                         ("core_steps.15.layer.mlp.gate.rem_delta", "blk.31.loop_lora.mlp.gate.rem_delta"),
                         ("coda.0.linear_attn.in_proj_qkv.lora_b", "blk.32.loop_lora.linear_attn.in_proj_qkv.lora_b"),
                         ("coda.7.self_attn.q_proj.lora_a", "blk.39.loop_lora.self_attn.q_proj.lora_a"),
                         ("workspace_entry.entry_a", "loop.workspace_entry.entry_a"),
                         ("workspace_entry.norm_s.weight", "loop.workspace_entry.norm_s.weight")):
            self.assertEqual(lag.map_name(st, CORE_START, CORE_END, CODA_LORA_LAYERS), want, st)
            self.assertIn(want, have, st)

    def test_unmappable_name_is_refused(self):
        """(3) a prefix the contract does not know fails instead of vanishing."""
        for bad in ("something_else.weight", "core_steps.mixer.mix_a",
                    "core_steps.x.mixer.mix_a", "coda.9.mlp.gate.lora_a"):
            sp = adapter_spec()
            sp[bad] = ("F32", (4,))
            with self.assertRaises(lag.SpecError, msg=bad):
                self.convert(spec=sp)

    def test_block_out_of_the_loop_range_is_refused(self):
        """(3) a core step past the window, or a coda layer past coda_lora_layers."""
        sp = adapter_spec()
        sp["core_steps.16.layer.mlp.gate.lora_a"] = ("F32", (RANK, HIDDEN))
        with self.assertRaisesRegex(lag.SpecError, "core_steps"):
            self.convert(spec=sp)


class TestMetadata(Temp):
    def test_arch_and_typed_keys(self):
        """(5) 13 keys, typed, with the sidecar's values; read back with our own reader.
        `gate_rank` is patch 0137's name for the entry projection's rank (defect D1)."""
        out, _sp = self.convert()
        g = lag.Gguf(out)
        self.assertEqual(g.text("general.architecture"), "qwen4exp_loop")
        want = {"qwen4exp_loop.loop.start": (lag.T_U32, 16),
                "qwen4exp_loop.loop.end": (lag.T_U32, 32),
                "qwen4exp_loop.loop.count": (lag.T_U32, 2),
                "qwen4exp_loop.loop.max_passes": (lag.T_U32, 8),
                "qwen4exp_loop.loop.entry_rank": (lag.T_U32, 128),
                "qwen4exp_loop.loop.gate_rank": (lag.T_U32, 128),   # = entry_rank (D1)
                "qwen4exp_loop.loop.mixer_rank": (lag.T_U32, 128),
                "qwen4exp_loop.loop.lora_rank": (lag.T_U32, 16),
                "qwen4exp_loop.loop.lora_alpha": (lag.T_F32, 32.0),
                "qwen4exp_loop.loop.coda_lora_layers": (lag.T_U32, 8),
                "qwen4exp_loop.loop.cd_omega": (lag.T_F32, 0.0),
                "qwen4exp_loop.loop.cd_ref": (lag.T_STR, "prev"),
                "qwen4exp_loop.loop.hc_count": (lag.T_U32, 4)}   # ckpt_final.json says prev
        keys = [k for k, _t, _r in g.kv if k.startswith("qwen4exp_loop.loop.")]
        self.assertEqual(sorted(keys), sorted(want), "the mode keys are not written by default")
        for k, (ty, val) in want.items():
            self.assertEqual(g.entry(k)[0], ty, k)
            if isinstance(val, str):
                self.assertEqual(g.text(k), val, k)
            else:
                self.assertAlmostEqual(g.scalar(k), val, places=6, msg=k)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.gate_rank"),
                         g.scalar("qwen4exp_loop.loop.entry_rank"))

    def test_gate_rank_is_the_entry_rank_and_the_ranks_stay_distinct(self):
        """(5, D1) the file carries gate_rank = entry_rank while entry, mixer and lora
        keep their own values: three numbers written, none collapsed into one."""
        side = json.loads(json.dumps(SIDECAR))
        side["loop_config"].update({"entry_rank": 64, "mixer_rank": 128, "lora_rank": 32})
        # the entry projection is the tensor whose shape follows entry_rank
        shapes = {"workspace_entry.entry_a": (64, 2 * HC_HIDDEN),
                  "workspace_entry.entry_b": (HC_HIDDEN, 64)}
        out, _sp = self.convert(sidecar=side, shapes=shapes, set_counts=True)
        g = lag.Gguf(out)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.entry_rank"), 64)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.gate_rank"), 64)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.mixer_rank"), 128)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.lora_rank"), 32)
        self.assertEqual(g.entry("qwen4exp_loop.loop.gate_rank")[0], lag.T_U32)
        self.assertEqual(g.info("loop.workspace_entry.entry_a")[1], [2 * HC_HIDDEN, 64])
        rep = lag.verify(self.a, self.s, out)          # the check mode passes on it too
        self.assertEqual(rep["ranks"]["gate_rank"], rep["ranks"]["entry_rank"])
        self.assertEqual(rep["ranks"]["mixer_rank"], 128)
        self.assertEqual(rep["ranks"]["lora_rank"], 32)
        self.assertEqual(rep["metadata_ok"], True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lag.print_report(rep, out)
        text = buf.getvalue()
        self.assertIn("gate_rank 64 = entry_rank 64, mixer_rank 128, lora_rank 32", text)
        self.assertIn("mixer_rank as well", text)  # entry != mixer is said out loud

    def test_mode_keys_on_request(self):
        """(5) the optional keys only when asked for, and then from the sidecar."""
        out, _sp = self.convert(argv_extra=["--with-mode-keys"])
        g = lag.Gguf(out)
        self.assertEqual(g.text("qwen4exp_loop.loop.s_hat_mode"), "mul_ref_rms")
        self.assertEqual(g.text("qwen4exp_loop.loop.mixer_source"), "core_exit")
        self.assertEqual(g.text("qwen4exp_loop.loop.loop_cd_rms_mode"), "global")
        self.assertEqual(g.scalar("qwen4exp_loop.loop.max_trained_passes"), 9)
        self.assertEqual(g.entry("qwen4exp_loop.loop.loop_cd_rms_match")[0], lag.T_BOOL)
        self.assertEqual(g.bool_value("qwen4exp_loop.loop.loop_cd_rms_match"), True)

    def test_mode_key_the_sidecars_lack_is_refused(self):
        """(6) a knob no sidecar states fails; the tool has no default for it."""
        side = json.loads(json.dumps(SIDECAR))
        side["loop_config"].pop("loop_cd_ref")
        mode = json.loads(json.dumps(MODE_SIDECAR))
        mode.pop("loop_cd_ref")
        with self.assertRaisesRegex(lag.SpecError, "loop_cd_ref"):
            self.convert(sidecar=side, mode_sidecar=mode, argv_extra=["--with-mode-keys"])

    def test_knobs_come_from_the_sidecar(self):
        """(6) another window moves the metadata and the tensor names with it."""
        side = json.loads(json.dumps(SIDECAR))
        side["loop_config"].update({"core_start": 20, "core_end": 30, "mixer_rank": 64,
                                    "coda_lora_layers": 8, "num_passes": 3, "lora_alpha": 16.0,
                                    "loop_cd_ref": "first", "loop_cd_omega": 0.25})
        sp = adapter_spec()
        moved = {n: v for n, v in sp.items() if not n.startswith("core_steps")}
        for i in range(10):
            moved["core_steps.%d.mixer.mix_a" % i] = ("F32", (64, HC_HIDDEN))
            moved["core_steps.%d.mixer.mix_b" % i] = ("F32", (HC_HIDDEN, 64))
            for sub in ("mlp.gate",):
                moved["core_steps.%d.layer.%s.lora_a" % (i, sub)] = ("F32", (RANK, HIDDEN))
        out, _sp = self.convert(spec=moved, sidecar=side, set_counts=True)
        g = lag.Gguf(out)
        self.assertAlmostEqual(g.scalar("qwen4exp_loop.loop.lora_alpha"), 16.0)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.start"), 20)
        self.assertEqual(g.scalar("qwen4exp_loop.loop.count"), 3)
        self.assertEqual(g.text("qwen4exp_loop.loop.cd_ref"), "first")
        self.assertAlmostEqual(g.scalar("qwen4exp_loop.loop.cd_omega"), 0.25)
        self.assertIn("blk.20.loop_mixer.mix_a", set(g.names))
        self.assertNotIn("blk.16.loop_mixer.mix_a", set(g.names))


class TestCheck(Temp):
    def test_check_counts(self):
        """(7) the adapter's 863 / 70,222,976, the file's 854 / 69,232,256, per group."""
        out, _sp = self.convert()
        rc = lag.main(["--adapter", self.a, "--sidecar", self.s, "--out", out,
                       "--mode-sidecar", self.m, "--verify-only"])
        self.assertEqual(rc, 0)
        rep = lag.verify(self.a, self.s, out)
        self.assertEqual(rep["adapter_tensors"], 863)
        self.assertEqual(rep["adapter_params"], 70222976)
        self.assertEqual(rep["sidecar_tensors"], 863)
        self.assertEqual(rep["sidecar_params"], 70222976)
        self.assertEqual(rep["dropped_tensors"], 9)
        self.assertEqual(rep["dropped_params"], 990720)
        self.assertEqual(rep["exported_tensors"], 854)
        self.assertEqual(rep["exported_params"], 69232256)
        self.assertEqual(rep["file_tensors"], 854)
        self.assertEqual(rep["file_params"], 69232256)
        self.assertEqual(rep["groups"], {"workspace_entry": 10, "loop_mixer": 144,
                                         "loop_lora.core": 560, "loop_lora.coda": 140})
        self.assertEqual(rep["metadata_ok"], True)
        self.assertEqual(rep["ranks"], {"gate_rank": 128, "entry_rank": 128, "mixer_rank": 128,
                                        "lora_rank": 16, "lora_alpha": 32.0})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lag.print_report(rep, out)
        text = buf.getvalue()
        self.assertIn("gate_rank 128 = entry_rank 128, mixer_rank 128, lora_rank 16", text)
        self.assertNotIn("as well", text)          # the ranks agree, so no divergence note

    def test_a_file_without_gate_rank_is_refused(self):
        """(5, D1) a file written before gate_rank existed fails the check, so nobody
        converts with the old tool and loads with the new loader."""
        out, _sp = self.convert()
        g = lag.Gguf(out)
        kv = [list(e) for e in g.kv if e[0] != "qwen4exp_loop.loop.gate_rank"]
        self.assertEqual(len(kv), len(g.kv) - 1)
        bad = self.p("no_gate.gguf")
        lag.write_gguf(bad, kv, [g.tensor(n) for n in g.names])
        with self.assertRaisesRegex(lag.SpecError, "qwen4exp_loop.loop.gate_rank is absent"):
            lag.verify([self.a], self.s, bad)

    def test_sidecar_disagreeing_with_the_header_fails(self):
        """(7, 8) a count the file does not carry is a loud failure."""
        # the shipped numbers in the sidecar, an adapter two tensors short of them
        self.convert(sidecar=SIDECAR, drop=("core_steps.0.mixer.gamma",
                                           "workspace_entry.norm_a.weight"))
        with self.assertRaisesRegex(lag.SpecError, "num_tensors"):
            lag.verify(self.a, self.s, self.p("loop.gguf"))

    def test_truncated_adapter_fails(self):
        """(8) the header's byte span must fit the file: a short download fails."""
        path = self.p("cut.safetensors")
        write_safetensors(path, adapter_spec())
        size = os.path.getsize(path)
        with open(path, "r+b") as f:
            f.truncate(size - 1024)
        with self.assertRaisesRegex(lag.SpecError, "cut short"):
            lag.Safetensors([path])

    def test_edited_output_fails(self):
        """(7) a tensor dropped from the written file is caught by the re-read."""
        out, _sp = self.convert()
        g = lag.Gguf(out)
        keep = [n for n in g.names if n != "blk.16.loop_mixer.mix_a"]
        lag.write_gguf(out, g.kv, [g.tensor(n) for n in keep], align=g.alignment)
        with self.assertRaisesRegex(lag.SpecError, "loop_mixer"):
            lag.verify(self.a, self.s, out)


class TestBaseMode(Temp):
    def small_base(self):
        kv = [["general.architecture", lag.T_STR, lag.enc("general.architecture", "str", "qwen4exp")[1]],
              ["qwen4exp.block_count", lag.T_U32, struct.pack("<I", 48)],
              ["qwen4exp.embedding_length", lag.T_U32, struct.pack("<I", HIDDEN)],
              ["tokenizer.ggml.tokens", lag.T_ARR,
               lag.enc("tokenizer.ggml.tokens", "str_arr", ["a", "b"])[1]]]
        ts = []
        for blk in range(48):
            name = "blk.%d.attn_norm.weight" % blk
            dims, ty = [HIDDEN], lag.F32
            ts.append(lag.Tensor(name, dims, ty, lambda d=b"\x00" * (HIDDEN * 4): (d,)))
        ts.append(lag.Tensor("output.weight", [HIDDEN, 8], lag.F32,
                             lambda d=b"\x11" * (HIDDEN * 8 * 4): (d,)))
        path = self.p("base.gguf")
        lag.write_gguf(path, kv, ts, align=32)
        return path, {t.name: t.data() for t in ts}, kv

    def test_base_tensors_and_metadata_survive(self):
        """(9) the trunk is byte for byte, the arch moves, the loop keys arrive."""
        base, trunks, kv = self.small_base()
        out, _sp = self.convert(out="full.gguf", argv_extra=["--base-gguf", base])
        g = lag.Gguf(out)
        self.assertEqual(g.text("general.architecture"), "qwen4exp_loop")
        self.assertEqual(g.scalar("qwen4exp.block_count"), 48)      # the trunk's own keys stay
        self.assertEqual(g.scalar("qwen4exp_loop.loop.start"), 16)
        # a metadata array the tool does not understand still comes back byte for
        # byte: this is what keeping the entries raw is for (numpy would re-derive it)
        self.assertEqual(g.entry("tokenizer.ggml.tokens")[1],
                         [e for e in kv if e[0] == "tokenizer.ggml.tokens"][0][2])
        for name, data in trunks.items():
            self.assertEqual(g.tensor(name).data(), data, name)
        self.assertEqual(len(g.names), len(trunks) + 854)
        self.assertEqual([n for n in g.names[:len(trunks)]], list(trunks),
                         "the trunk keeps its place and order")

    def test_base_short_of_the_coda_is_refused(self):
        """(9) a trunk that has no blk.39 cannot carry the coda LoRA."""
        base, _trunks, _kv = self.small_base()
        g = lag.Gguf(base)
        kv = [e for e in g.kv if e[0] != "qwen4exp.block_count"]
        kv.append(["qwen4exp.block_count", lag.T_U32, struct.pack("<I", 39)])
        lag.write_gguf(base, kv, [g.tensor(n) for n in g.names], align=g.alignment)
        with self.assertRaisesRegex(lag.SpecError, "block_count"):
            self.convert(out="full.gguf", argv_extra=["--base-gguf", base])

    def test_mirror_hparams(self):
        """(9) the opt-in copy of the trunk hparams under the loop arch's prefix."""
        base, _trunks, _kv = self.small_base()
        out, _sp = self.convert(out="full.gguf",
                                argv_extra=["--base-gguf", base, "--mirror-hparams"])
        g = lag.Gguf(out)
        self.assertEqual(g.scalar("qwen4exp_loop.block_count"), 48)
        self.assertEqual(g.scalar("qwen4exp_loop.embedding_length"), HIDDEN)

    def test_mirror_is_the_default_for_a_trunk_shaped_base(self):
        """A base conversion without the flag still gets the loop arch's own hparams:
        a real trunk converted without them came up as "key not found in model:
        qwen4exp_loop.context_length", so the alias copy is not an option a user forgets."""
        base, _trunks, _kv = self.small_base()
        out, _sp = self.convert(out="full.gguf", argv_extra=["--base-gguf", base])
        g = lag.Gguf(out)
        self.assertEqual(g.scalar("qwen4exp_loop.embedding_length"), HIDDEN)
        self.assertEqual(g.scalar("qwen4exp_loop.block_count"), 48)

    def test_no_mirror_writes_the_pass_through(self):
        base, _trunks, _kv = self.small_base()
        out, _sp = self.convert(out="full.gguf",
                                argv_extra=["--base-gguf", base, "--no-mirror-hparams"])
        g = lag.Gguf(out)
        self.assertFalse(g.has("qwen4exp_loop.block_count"))
        self.assertEqual(g.scalar("qwen4exp.block_count"), 48)

    def test_foreign_arch_is_refused(self):
        base, _trunks, _kv = self.small_base()
        g = lag.Gguf(base)
        kv = [e for e in g.kv if e[0] != "general.architecture"]
        kv.append(["general.architecture", lag.T_STR,
                   lag.enc("general.architecture", "str", "qwen35moe")[1]])
        lag.write_gguf(base, kv, [g.tensor(n) for n in g.names], align=g.alignment)
        with self.assertRaisesRegex(lag.SpecError, "architecture"):
            self.convert(out="full.gguf", argv_extra=["--base-gguf", base])


class TestGuards(Temp):
    def test_dtype_the_loader_has_no_table_for_is_refused(self):
        """(10) the v1 loop table is F32; a BF16 tensor fails instead of being widened."""
        with self.assertRaisesRegex(lag.SpecError, "BF16"):
            self.convert(dtypes={"workspace_entry.entry_a": "BF16"})

    def test_shape_not_matching_its_bytes_is_refused(self):
        """(2) a header whose shape and byte span disagree is not a tensor table."""
        path = self.p("odd.safetensors")
        sp = adapter_spec()
        write_safetensors(path, sp, span={"workspace_entry.entry_a": 16384})
        with self.assertRaisesRegex(lag.SpecError, "shape"):
            lag.Safetensors([path])

    def test_empty_adapter_is_refused(self):
        with self.assertRaisesRegex(lag.SpecError, "no loop tensors"):
            self.convert(spec={})


if __name__ == "__main__":
    unittest.main()


def make_trunk(d, name="base", block_count=48, arch="qwen4exp"):
    """A small trunk GGUF: 48 blk.* tensors plus an output tensor and a raw-array
    metadata entry, the same shape the split has to re-deliver."""
    kv = [["general.architecture", lag.T_STR, lag.enc("general.architecture", "str", arch)[1]],
          ["qwen4exp.block_count", lag.T_U32, struct.pack("<I", block_count)],
          ["qwen4exp.embedding_length", lag.T_U32, struct.pack("<I", HIDDEN)],
          ["tokenizer.ggml.tokens", lag.T_ARR,
           lag.enc("tokenizer.ggml.tokens", "str_arr", ["a", "b"])[1]]]
    ts = []
    for blk in range(block_count):
        name_t = "blk.%d.attn_norm.weight" % blk
        ts.append(lag.Tensor(name_t, [HIDDEN], lag.F32,
                             lambda d=b"\x00" * (HIDDEN * 4): (d,)))
    ts.append(lag.Tensor("output.weight", [HIDDEN, 8], lag.F32,
                         lambda d=b"\x11" * (HIDDEN * 8 * 4): (d,)))
    path = os.path.join(d, name + ".gguf")
    lag.write_gguf(path, kv, ts, align=32)
    return path, {t.name: t.data() for t in ts}, kv


def write_split(trunk_path, prefix, count):
    """Split a trunk GGUF into `count` shards (contiguous tensor ranges, the same
    metadata in every shard, the split.* keys written per shard). Returns the paths."""
    g = lag.Gguf(trunk_path)
    names = list(g.names)
    per = (len(names) + count - 1) // count
    paths = []
    for i in range(count):
        piece = names[i * per:(i + 1) * per]
        kv = [list(e) for e in g.kv if e[0] not in ("split.count", "split.no", "split.tensors.count")]
        kv += [["split.no", lag.T_U16, struct.pack("<H", i)],
               ["split.count", lag.T_U16, struct.pack("<H", count)],
               ["split.tensors.count", lag.T_U32, struct.pack("<I", len(names))]]
        ts = [g.tensor(n) for n in piece]
        out = "%s-%05d-of-%05d.gguf" % (prefix, i + 1, count)
        lag.write_gguf(out, kv, ts, align=g.alignment)
        paths.append(out)
    return paths


class TestSplitBase(Temp):
    def split_base(self, count=3, arch="qwen4exp"):
        trunk, trunks, kv = make_trunk(self.d, arch=arch)
        shards = write_split(trunk, self.p("base"), count)
        return trunk, trunks, kv, shards

    def convert_split(self, shards):
        a, s, m, sp = self.make_adapter()
        argv = ["--adapter", a, "--sidecar", s, "--out", self.p("loop.gguf")]
        if m:
            argv += ["--mode-sidecar", m]
        for p in shards:
            argv += ["--base-gguf", p]
        rc = lag.main(argv)
        self.assertEqual(rc, 0)
        return self.p("loop.gguf"), sp

    def test_split_converts_bit_identical_to_the_unsplit_trunk(self):
        """(split) the 3-shard trunk and the unsplit trunk produce byte-identical files."""
        trunk, trunks, kv, shards = self.split_base()
        single = self.p("unsplit.gguf")
        a, s, m, sp = self.make_adapter()
        argv = ["--adapter", a, "--sidecar", s, "--out", single, "--base-gguf", trunk]
        if m:
            argv += ["--mode-sidecar", m]
        self.assertEqual(lag.main(argv), 0)
        out, _sp = self.convert_split(shards)
        with open(single, "rb") as f:
            want = f.read()
        with open(out, "rb") as f:
            got = f.read()
        self.assertEqual(got, want)
        g = lag.Gguf(out)
        self.assertEqual(g.text("general.architecture"), "qwen4exp_loop")
        for key in ("split.count", "split.no", "split.tensors.count"):
            self.assertFalse(g.has(key), "%s must be removed" % key)
        self.assertEqual(g.scalar("qwen4exp.block_count"), 48)

    def test_discovery_through_the_split_name(self):
        """(split) one split-named path is discovered through split.count."""
        trunk, trunks, kv, shards = self.split_base()
        out = self.p("loop.gguf")
        a, s, m, sp = self.make_adapter()
        argv = ["--adapter", a, "--sidecar", s, "--out", out,
                "--base-gguf", shards[0]]
        if m:
            argv += ["--mode-sidecar", m]
        self.assertEqual(lag.main(argv), 0)
        g = lag.Gguf(out)
        self.assertEqual([t for t in g.names if t.endswith(".attn_norm.weight")],
                         ["blk.%d.attn_norm.weight" % b for b in range(48)])

    def test_missing_shard_is_refused_by_name(self):
        trunk, trunks, kv, shards = self.split_base()
        os.remove(shards[2])
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, shards[2]):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0]])

    def test_duplicate_split_no_is_refused_by_name(self):
        trunk, trunks, kv, shards = self.split_base()
        g = lag.Gguf(shards[1])
        kv2 = [e for e in g.kv if e[0] != "split.no"]
        kv2.append(["split.no", lag.T_U16, struct.pack("<H", 0)])
        lag.write_gguf(shards[1], kv2, [g.tensor(n) for n in g.names], align=g.alignment)
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, "split.no"):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0], "--base-gguf", shards[1],
                      "--base-gguf", shards[2]])

    def test_architecture_differing_is_refused_by_name(self):
        trunk, trunks, kv, shards = self.split_base()
        g = lag.Gguf(shards[1])
        kv2 = [e for e in g.kv if e[0] != "general.architecture"]
        kv2.append(["general.architecture", lag.T_STR,
                    lag.enc("general.architecture", "str", "qwen35moe")[1]])
        lag.write_gguf(shards[1], kv2, [g.tensor(n) for n in g.names], align=g.alignment)
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, shards[1]):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0], "--base-gguf", shards[1],
                      "--base-gguf", shards[2]])

    def test_tail_shards_with_only_split_keys_are_accepted(self):
        """A real IQ3_S pair: shard 0 carries the whole model metadata, the tail shard
        only split.no/split.count/split.tensors.count. That shape is a valid split trunk."""
        trunk, trunks, kv, shards = self.split_base()
        g0 = lag.Gguf(shards[0])
        for sh in shards[1:]:
            g = lag.Gguf(sh)
            kv2 = [list(e) for e in g.kv if e[0] in ("split.no", "split.count", "split.tensors.count")]
            lag.write_gguf(sh, kv2, [g.tensor(n) for n in g.names], align=g0.alignment)
        a, s, m, sp = self.make_adapter()
        rc = lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                       "--base-gguf", shards[0], "--base-gguf", shards[1],
                       "--base-gguf", shards[2]])
        self.assertEqual(rc, 0)
        out = lag.Gguf(self.p("x.gguf"))
        self.assertEqual(out.text("general.architecture"), "qwen4exp_loop")
        self.assertFalse(out.has("split.no"))
        self.assertFalse(out.has("split.count"))

    def test_count_disagreeing_with_the_paths_is_refused(self):
        trunk, trunks, kv, shards = self.split_base()
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, "split.count"):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0], "--base-gguf", shards[1]])

    def test_tensor_in_two_shards_is_refused_by_name(self):
        trunk, trunks, kv, shards = self.split_base()
        # hand a second copy of a tensor into shard 2's metadata and payload
        g2 = lag.Gguf(shards[2])
        g0 = lag.Gguf(shards[0])
        name = g0.names[0]
        shard2_names = list(g2.names) + [name]
        ts = [g2.tensor(n) for n in list(g2.names)] + [g0.tensor(name)]
        kv2 = [list(e) for e in g2.kv]
        kv2 = [e for e in kv2 if e[0] != "split.tensors.count"]
        kv2.append(["split.tensors.count", lag.T_U32, struct.pack("<I", len(shard2_names))])
        lag.write_gguf(shards[2], kv2, ts, align=g2.alignment)
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, "two shards"):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0], "--base-gguf", shards[1],
                      "--base-gguf", shards[2]])

    def test_tensors_count_disagreeing_is_refused(self):
        trunk, trunks, kv, shards = self.split_base()
        g0 = lag.Gguf(shards[0])
        kv2 = [list(e) for e in g0.kv if e[0] != "split.tensors.count"]
        kv2.append(["split.tensors.count", lag.T_U32, struct.pack("<I", 1000)])
        lag.write_gguf(shards[0], kv2, [g0.tensor(n) for n in g0.names], align=g0.alignment)
        a, s, m, sp = self.make_adapter()
        with self.assertRaisesRegex(lag.SpecError, "split.tensors.count"):
            lag.main(["--adapter", a, "--sidecar", s, "--out", self.p("x.gguf"),
                      "--base-gguf", shards[0], "--base-gguf", shards[1],
                      "--base-gguf", shards[2]])


class TestGgmlTypes(Temp):
    """The pin's quant types beyond 29: a trunk that uses them must convert, not refuse."""

    def test_newer_quant_types_resolve(self):
        # values a block / bytes a block, from the pin's ggml-common.h and type_traits
        for ty, blck, size, name in ((39, 32, 17, "MXFP4"), (41, 128, 18, "Q1_0"),
                                     (42, 64, 18, "Q2_0")):
            self.assertEqual(lag.GGML[ty], (name, blck, size))
            self.assertEqual(lag.nbytes((256, 256), ty),
                             (256 * 256 // blck) * size)
