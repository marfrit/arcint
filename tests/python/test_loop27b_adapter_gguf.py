#!/usr/bin/env python3
"""Tests for tools/loop27b_adapter_gguf.py — the 27B loop adapter -> qwen35_loop GGUF.

Red first, synthetic only: the adapter's payload is gated under the untrusted-model
rule, so every byte here is written by this file. The shapes are the real artifact's
(SPEC 1.1's census of 682 and the axis sizes of ref/q27_ckpt_final_header.json),
scaled down to n_embd 8 so the fixture is kilobytes, not 251 MB.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOL = os.path.join(ROOT, "tools", "loop27b_adapter_gguf.py")
sys.path.insert(0, os.path.dirname(TOOL))
import loop27b_adapter_gguf as L                                    # noqa: E402

# --- the artifact's schema, at n_embd 8 -----------------------------------------------------
H = 8
ENTRY_RANK = MIXER_RANK = 4
LORA_RANK = 4
GATE_SLOTS = 7                          # loop.max_passes - 1, max_passes 8
CORE_START, CORE_END, CODA = 24, 40, 12
INTERVAL = 4                            # full_attention_interval
DIM = {                                 # site -> (in, out) per GGUF order is irrelevant here:
    "qkv": (H, 2 * H), "ra": (H, 6), "rb": (H, 6), "gate": (2 * H, H),
    "q": (H, 20), "k": (H, 2), "v": (H, 2), "o": (2 * H, H),
    "up": (H, 3 * H), "down": (3 * H, H),
}
PROJ = {                                # the adapter's own module.project names
    "qkv": ("linear_attn", "in_proj_qkv"), "ra": ("linear_attn", "in_proj_a"),
    "rb": ("linear_attn", "in_proj_b"), "gate": ("linear_attn", "out_proj"),
    "q": ("self_attn", "q_proj"), "k": ("self_attn", "k_proj"), "v": ("self_attn", "v_proj"),
    "o": ("self_attn", "o_proj"), "up": ("mlp", "up_proj"), "down": ("mlp", "down_proj"),
}
GDN_SITES, ATTN_SITES = ["qkv", "ra", "rb", "gate", "up", "down"], ["q", "k", "v", "o", "up", "down"]


def is_attn(abs_blk):
    return (abs_blk + 1) % INTERVAL == 0


def adapter_keys():
    """Every key of the artifact, in SPEC 1.1's census: 10 + 144 + 384 + 144 = 682."""
    k = {"workspace_entry.norm_s.weight": [H], "workspace_entry.norm_a.weight": [H],
         "workspace_entry.g_state_base": [H], "workspace_entry.g_mix_base": [H],
         "workspace_entry.g_state_pass": [GATE_SLOTS, H], "workspace_entry.g_state_rem": [GATE_SLOTS, H],
         "workspace_entry.g_mix_pass": [GATE_SLOTS, H], "workspace_entry.g_mix_rem": [GATE_SLOTS, H],
         "workspace_entry.entry_a": [ENTRY_RANK, 2 * H], "workspace_entry.entry_b": [H, ENTRY_RANK]}
    for n in range(CORE_END - CORE_START):
        p = "core_steps.%d.mixer." % n
        k[p + "norm.weight"] = [H]
        k[p + "gamma"] = [H]
        k[p + "delta_kappa"] = [H]
        for leaf in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            k[p + leaf] = [GATE_SLOTS, H]
        k[p + "mix_a"] = [MIXER_RANK, H]
        k[p + "mix_b"] = [H, MIXER_RANK]
        for site in (ATTN_SITES if is_attn(CORE_START + n) else GDN_SITES):
            mod, proj = PROJ[site]
            d_in, d_out = DIM[site]
            b = "core_steps.%d.layer.%s.%s." % (n, mod, proj)
            k[b + "lora_a"] = [LORA_RANK, d_in]
            k[b + "lora_b"] = [d_out, LORA_RANK]
            k[b + "pass_delta"] = [GATE_SLOTS, LORA_RANK]
            k[b + "rem_delta"] = [GATE_SLOTS, LORA_RANK]
    for j in range(CODA):
        for site in (ATTN_SITES if is_attn(CORE_END + j) else GDN_SITES):
            mod, proj = PROJ[site]
            d_in, d_out = DIM[site]
            b = "coda.%d.%s.%s." % (j, mod, proj)
            k[b + "lora_a"] = [LORA_RANK, d_in]
            k[b + "lora_b"] = [d_out, LORA_RANK]
    return k


SIDECAR = {"version": 2, "step": 250, "loop_config": {
    "core_start": CORE_START, "core_end": CORE_END, "num_passes": 4, "mode": "gated_workspace",
    "mixer_rank": MIXER_RANK, "entry_rank": ENTRY_RANK, "lora_rank": LORA_RANK, "lora_alpha": 32.0,
    "coda_lora_rank": LORA_RANK, "coda_lora_layers": CODA, "max_passes": GATE_SLOTS + 1,
    "per_pass_conditioning": True, "enable_dflash_bridges": False}}


def value(name, shape):
    """A deterministic payload: the i-th float is i + a per-name offset, so a transposition
    or an axis mix-up changes bytes and a copy of the right order does not."""
    n = 1
    for d in shape:
        n *= d
    logical = name[:-7] if name.endswith(".weight") else name
    seed = sum(ord(c) for c in logical) % 9973
    return struct.pack("<%df" % n, *[3.0 * ((i * 37 + seed) % 251) / 251.0 - 1.5 for i in range(n)])


def write_safetensors(path, tensors, dtypes=None):
    """dtypes: name -> safetensors dtype (default F32). The payload always holds
    prod(shape)*itemsize bytes, so a wrong dtype is a header lie the reader must catch."""
    header, off, blobs = {}, 0, []
    for name, shape in tensors.items():
        dt = (dtypes or {}).get(name, "F32")
        n = 1
        for d in shape:
            n *= d
        raw = value(name, shape)[:n * L.ST_DTYPE_BYTES[dt]]
        raw += b"\0" * (n * L.ST_DTYPE_BYTES[dt] - len(raw))
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


def write_base_gguf(path, arch="qwen35", n_layer=CORE_END + CODA, extra_tensors=True):
    """A stand-in for the served trunk: qwen35.* hparams and a few blk tensors, quantized-like
    (F16, so a byte-verbatim copy is visible in the output)."""
    kv = [("general.architecture", L.T_STR, arch), ("general.name", L.T_STR, "Qwen3.8-27B"),
          ("general.file_type", L.T_U32, 0), ("general.alignment", L.T_U32, 32),
          (arch + ".embedding_length", L.T_U32, H), (arch + ".block_count", L.T_U32, n_layer),
          (arch + ".head_count", L.T_U32, 4), (arch + ".feed_forward_length", L.T_U32, 3 * H),
          (arch + ".rope.freq_base", L.T_F32, 1000000.0),
          (arch + ".attention.q_lora_rank", L.T_U32, 1536)]
    enc_kv = [[k, t, _raw(t, v)] for k, t, v in kv]
    ts = []
    if extra_tensors:
        for b in range(n_layer):
            ts.append(L.Tensor("blk.%d.attn_norm.weight" % b, [H], 1,
                               [struct.pack("<%dH" % H, *range(H))], H * 2))
        ts.append(L.Tensor("output_norm.weight", [H], 1, [struct.pack("<%dH" % H, *range(H))], H * 2))
    L.write_gguf(path, enc_kv, ts, align=32)


def _raw(t, v):
    return L.enc("x", {L.T_STR: "str", L.T_U32: "u32", L.T_F32: "float", L.T_BOOL: "bool"}[t], v)[1]


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="loop27b-conv-")
        self.st = os.path.join(self.dir, "ckpt_final.safetensors")
        self.sc = os.path.join(self.dir, "ckpt_final.json")
        self.out = os.path.join(self.dir, "loop.gguf")
        self.keys = adapter_keys()
        self.assertEqual(len(self.keys), 682, "the fixture must be the artifact's census")
        write_safetensors(self.st, self.keys)
        self.write_sidecar(SIDECAR)

    def write_sidecar(self, obj):
        with open(self.sc, "w") as f:
            json.dump(obj, f)

    def run_tool(self, *args, expect=0):
        cmd = [sys.executable, TOOL, "--adapter", self.st, "--sidecar", self.sc] + list(args)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if expect == 0:
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0, "the tool accepted a file it must refuse:\n" + p.stdout)
        return p

    def convert(self, *args, expect=0):
        return self.run_tool("--out", self.out, "--check", *args, expect=expect)


class TestPlacement(Temp):
    def test_names_and_dims(self):
        self.convert()
        g = L.Gguf(self.out)
        want = {
            "loop_entry_norm_s": [H], "loop_entry_a": [2 * H, ENTRY_RANK],
            "loop_entry_b": [ENTRY_RANK, H], "loop_entry_g_state_pass": [H, GATE_SLOTS],
            "loop_entry_g_mix_rem": [H, GATE_SLOTS],
            "blk.24.loop_mix_norm": [H], "blk.24.loop_mix_delta_kappa": [H],
            "blk.24.loop_mix_gamma_pass": [H, GATE_SLOTS], "blk.24.loop_mix_dkappa_rem": [H, GATE_SLOTS],
            "blk.24.loop_mix_a": [H, MIXER_RANK], "blk.24.loop_mix_b": [MIXER_RANK, H],
            "blk.24.lora_qkv_a": [H, LORA_RANK], "blk.24.lora_qkv_b": [LORA_RANK, 2 * H],
            "blk.24.lora_qkv_pass": [LORA_RANK, GATE_SLOTS], "blk.24.lora_gate_rem": [LORA_RANK, GATE_SLOTS],
            "blk.24.lora_down_a": [3 * H, LORA_RANK], "blk.24.lora_up_rem": [LORA_RANK, GATE_SLOTS],
            "blk.27.lora_q_a": [H, LORA_RANK], "blk.27.lora_o_b": [LORA_RANK, H],
            "blk.40.lora_qkv_a": [H, LORA_RANK], "blk.40.lora_gate_a": [2 * H, LORA_RANK],
            "blk.51.lora_down_b": [LORA_RANK, H], "blk.51.lora_up_a": [H, LORA_RANK],
        }
        for name, dims in want.items():
            self.assertEqual(g.info(name)[1], dims, "%s dims" % name)
            self.assertEqual(g.info(name)[2], 0, "%s must be F32" % name)
        # an attention block carries no GDN sites and a GDN block no q/k/v/o
        for n in range(CORE_END - CORE_START):
            b = CORE_START + n
            for site in (ATTN_SITES if is_attn(b) else GDN_SITES):
                g.info("blk.%d.lora_%s_a" % (b, site))
            for site in (GDN_SITES if is_attn(b) else ATTN_SITES):
                if site in ("up", "down"):
                    continue
                with self.assertRaises(L.SpecError):
                    g.info("blk.%d.lora_%s_a" % (b, site))
        self.assertEqual(sum(1 for n in g.names if n.startswith("loop_entry_")), 10)
        self.assertEqual(sum(1 for n in g.names if ".loop_mix_" in n), 144)
        self.assertEqual(sum(1 for n in g.names if ".lora_" in n and int(n.split(".")[1]) < CORE_END), 384)
        self.assertEqual(sum(1 for n in g.names if ".lora_" in n and int(n.split(".")[1]) >= CORE_END), 144)

    def test_gate_axis_is_the_second_dim(self):
        """[7,5120] -> [5120,7]: the reversal, not a permutation, so the bytes must not move."""
        self.convert()
        g = L.Gguf(self.out)
        src = L.Safetensors([self.st])
        for key, tgt in (("workspace_entry.g_state_pass", "loop_entry_g_state_pass"),
                         ("core_steps.5.mixer.gamma_rem", "blk.29.loop_mix_gamma_rem"),
                         ("core_steps.3.layer.mlp.up_proj.pass_delta", "blk.27.lora_up_pass")):
            self.assertEqual(g.tensor(tgt).data(), src.raw(key), tgt)
            self.assertEqual(g.info(tgt)[1], list(reversed(src.t[key][2])), tgt)

    def test_round_trip_bytes(self):
        """Read back through the tool's own reader: every placed tensor equals its input."""
        self.convert()
        g = L.Gguf(self.out)
        p = L.plan([self.st], self.sc, census=682)
        self.assertEqual(len(p["placed"]), 682)
        for name, tgt, dims, _size in p["placed"]:
            self.assertEqual(g.info(tgt)[1], dims, tgt)
            self.assertEqual(g.tensor(tgt).data(), p["st"].raw(name), "%s from %s" % (tgt, name))

    def test_weight_suffix_is_tolerated_not_required(self):
        """The artifact spells the RMSNorm leaves `.weight` and the rest bare. Both spellings
        map to the same target; neither is required."""
        swapped = {}
        for k, s in self.keys.items():
            swapped[k[:-7] if k.endswith(".weight") else k + ".weight"] = s
        other = os.path.join(self.dir, "spelling.safetensors")
        write_safetensors(other, swapped)
        out2 = os.path.join(self.dir, "spelling.gguf")
        rc = subprocess.run([sys.executable, TOOL, "--adapter", other, "--sidecar", self.sc,
                             "--out", out2, "--check"], capture_output=True, text=True)
        self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
        self.convert()
        a, b = L.Gguf(self.out), L.Gguf(out2)
        self.assertEqual(sorted(a.names), sorted(b.names))
        for n in a.names:
            self.assertEqual(a.tensor(n).data(), b.tensor(n).data(), n)


class TestMetadata(Temp):
    def test_keys_from_the_sidecar(self):
        self.convert()
        g = L.Gguf(self.out)
        want = {"start": CORE_START, "end": CORE_END, "count": 4, "max_passes": 8,
                "gate_slots": 7, "entry_rank": ENTRY_RANK, "mixer_rank": MIXER_RANK,
                "lora_rank": LORA_RANK, "lora_alpha": 32.0, "coda_lora_layers": CODA}
        for suffix, val in want.items():
            self.assertAlmostEqual(g.value("qwen35_loop.loop." + suffix), val, msg=suffix)
        self.assertEqual(g.text("general.architecture"), "qwen35_loop")
        for absent in ("gate_rank", "hc_count", "t_max", "varying", "cd_omega", "residual_mix_rank"):
            self.assertFalse(g.has("qwen35_loop.loop." + absent), absent)

    def test_t_max_only_when_the_artifact_states_it(self):
        sc = json.loads(json.dumps(SIDECAR))
        sc["T_max"] = 4
        self.write_sidecar(sc)
        self.convert()
        self.assertEqual(L.Gguf(self.out).value("qwen35_loop.loop.t_max"), 4)

    def test_cd_keys_from_the_sidecar_or_the_command_line(self):
        """Neither artifact states a LoopCD knob, so the converter writes none (0422's documented
        default is the reference's own value) unless the operator states one."""
        self.convert()
        g = L.Gguf(self.out)
        self.assertFalse(g.has("qwen35_loop.loop.cd_omega"))
        self.convert("--set", "loop.cd_omega=0.15", "--set", "loop.cd_ref=prev",
                     "--set", "loop.cd_rms_match=true", "--set", "loop.cd_thinking=true")
        g = L.Gguf(self.out)
        self.assertAlmostEqual(g.value("qwen35_loop.loop.cd_omega"), 0.15, places=6)
        self.assertEqual(g.value("qwen35_loop.loop.cd_ref"), "prev")
        self.assertTrue(g.value("qwen35_loop.loop.cd_rms_match"))
        self.assertTrue(g.value("qwen35_loop.loop.cd_thinking"))

    def test_a_knob_no_sidecar_states_is_refused(self):
        for drop in ("core_start", "num_passes", "max_passes", "lora_rank", "coda_lora_layers",
                     "lora_alpha", "entry_rank", "mixer_rank", "core_end"):
            sc = json.loads(json.dumps(SIDECAR))
            sc["loop_config"].pop(drop)
            self.write_sidecar(sc)
            p = self.convert(expect=1)
            self.assertIn("no sidecar states", p.stderr, drop)

    def test_retired_and_foreign_keys_are_refused(self):
        for key, val in (("gate_rank", 128), ("hc_count", 4), ("residual_mix_rank", 64)):
            sc = json.loads(json.dumps(SIDECAR))
            sc["loop_config"][key] = val
            self.write_sidecar(sc)
            p = self.convert(expect=1)
            self.assertIn("loop.%s" % key, p.stderr)
        sc = json.loads(json.dumps(SIDECAR))
        sc["loop_config"]["varying"] = True
        self.write_sidecar(sc)
        self.assertIn("per PASS", self.convert(expect=1).stderr)

    def test_gate_slots_is_max_passes_minus_one(self):
        sc = json.loads(json.dumps(SIDECAR))
        sc["loop_config"]["max_passes"] = 6
        sc["loop_config"]["num_passes"] = 3
        for k in list(self.keys):                          # the gate arrays must follow
            if k.endswith(("_pass", "_rem", "pass_delta", "rem_delta")):
                self.keys[k] = [5, self.keys[k][1]]
        self.write_sidecar(sc)
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0")                  # a different artifact, not 682
        # ... and a file whose gates disagree with the sidecar is refused, naming both shapes
        self.keys["workspace_entry.g_state_pass"] = [7, H]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("loop.gate_slots", p.stderr)
        self.assertIn("workspace_entry.g_state_pass", p.stderr)


class TestRefusals(Temp):
    def mutate(self, key, shape):
        self.keys[key] = shape
        write_safetensors(self.st, self.keys)

    def drop(self, key):
        self.keys.pop(key)
        write_safetensors(self.st, self.keys)

    def test_unknown_prefix(self):
        self.keys["mtp.head.gate.weight"] = [H]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("unknown adapter prefix", p.stderr)
        self.assertIn("mtp.head", p.stderr)

    def test_dflash_bridges_are_dropped_while_the_sidecar_disables_them(self):
        self.keys["dflash_bridges.0.gate.weight"] = [H]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0")
        self.assertIn("dropped 1", p.stdout)
        sc = json.loads(json.dumps(SIDECAR))
        sc["loop_config"]["enable_dflash_bridges"] = True
        self.write_sidecar(sc)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("dflash_bridges", p.stderr)

    def test_a_dropped_tensor_is_a_refusal_not_a_hole(self):
        self.drop("core_steps.7.mixer.dkappa_rem")
        p = self.convert("--census", "0", expect=1)
        self.assertIn("dkappa_rem", p.stderr)

    def test_a_dropped_site_leaf_is_named(self):
        self.drop("core_steps.2.layer.linear_attn.in_proj_qkv.rem_delta")
        p = self.convert("--census", "0", expect=1)
        self.assertIn("blk.26.lora_qkv_rem", p.stderr)

    def test_a_half_a_site_is_named(self):
        for k in list(self.keys):
            if k.startswith("core_steps.2.layer.linear_attn.out_proj."):
                self.keys.pop(k)
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("blk.26", p.stderr)

    def test_rank_axis_disagreeing_with_the_sidecar(self):
        self.keys["core_steps.0.layer.mlp.up_proj.lora_b"] = [6, 6]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("rank axis", p.stderr)
        self.assertIn("core_steps.0.layer.mlp.up_proj.lora_b", p.stderr)

    def test_lora_a_rank_axis(self):
        self.keys["coda.4.mlp.down_proj.lora_a"] = [12, 3 * H]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("rank axis", p.stderr)

    def test_coda_index_outside_the_coda(self):
        for j in (12, 40):
            self.keys["coda.%d.linear_attn.in_proj_qkv.lora_a" % j] = [LORA_RANK, H]
            write_safetensors(self.st, self.keys)
            p = self.convert("--census", "0", expect=1)
            self.assertIn("coda.%d is outside 0..%d" % (j, CODA - 1), p.stderr)
            self.keys.pop("coda.%d.linear_attn.in_proj_qkv.lora_a" % j)

    def test_coda_has_no_per_pass_gates(self):
        self.keys["coda.2.mlp.up_proj.pass_delta"] = [GATE_SLOTS, LORA_RANK]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("the coda carries no per-pass gates", p.stderr)

    def test_gamma_must_be_gate_slots_by_n_embd(self):
        self.mutate("core_steps.9.mixer.gamma_pass", [H, GATE_SLOTS])   # already flipped
        p = self.convert(expect=1)
        self.assertIn("core_steps.9.mixer.gamma_pass", p.stderr)
        self.assertIn("blk.33.loop_mix_gamma_pass", p.stderr)

    def test_gate_rank_of_the_entry_is_the_sidecar_s(self):
        self.mutate("workspace_entry.entry_a", [ENTRY_RANK + 1, 2 * H])
        p = self.convert(expect=1)
        self.assertIn("workspace_entry.entry_a", p.stderr)
        self.assertIn("loop.entry_rank", p.stderr.replace("loader's table", "loop.entry_rank"))

    def test_no_site_for_an_unknown_project(self):
        self.keys["core_steps.1.layer.mlp.gate_proj.lora_a"] = [LORA_RANK, H]
        write_safetensors(self.st, self.keys)
        p = self.convert("--census", "0", expect=1)
        self.assertIn("no site short form", p.stderr)
        self.assertIn("gate_proj", p.stderr)

    def test_a_window_that_does_not_match_the_names(self):
        sc = json.loads(json.dumps(SIDECAR))
        sc["loop_config"]["core_end"] = CORE_END - 1
        self.write_sidecar(sc)
        p = self.convert(expect=1)
        self.assertIn("core_steps.15", p.stderr)

    def test_non_f32_is_refused(self):
        for dt in ("F16", "BF16", "I32", "F64", "U8"):
            write_safetensors(self.st, self.keys, {"core_steps.0.mixer.gamma": dt})
            p = self.convert(expect=1)
            self.assertIn("core_steps.0.mixer.gamma", p.stderr)
            self.assertIn(dt, p.stderr)
        write_safetensors(self.st, self.keys)          # F32 everywhere converts

    def test_a_truncated_shard_is_refused(self):
        write_safetensors(self.st, self.keys)
        size = os.path.getsize(self.st)
        with open(self.st, "r+b") as f:
            f.truncate(size - 4096)
        p = self.convert(expect=1)
        self.assertIn("cut short", p.stderr)

    def test_the_census_is_a_refusal_too(self):
        p = self.convert("--census", "700", expect=1)
        self.assertIn("census", p.stderr)
        self.assertIn("682", p.stderr)


class TestBaseMode(Temp):
    def setUp(self):
        Temp.setUp(self)
        self.base = os.path.join(self.dir, "trunk.gguf")
        write_base_gguf(self.base)

    def test_served_file_is_base_plus_adapter(self):
        self.convert("--base-gguf", self.base, "--mirror-hparams")
        g = L.Gguf(self.out)
        self.assertEqual(g.text("general.architecture"), "qwen35_loop")
        b = L.Gguf(self.base)
        for n in b.names:                                   # the trunk, byte-verbatim
            self.assertEqual(g.tensor(n).data(), b.tensor(n).data(), n)
            self.assertEqual(g.info(n)[1], b.info(n)[1], n)
        self.assertEqual(len(g.names), len(b.names) + 682)
        self.assertEqual(g.scalar("qwen35_loop.embedding_length"), H)
        self.assertEqual(g.scalar("qwen35.embedding_length"), H)
        self.assertEqual(g.scalar("qwen35_loop.block_count"), CORE_END + CODA)
        self.assertAlmostEqual(g.value("qwen35_loop.rope.freq_base"), 1000000.0, places=2)
        self.assertEqual(g.info("blk.24.attn_norm.weight")[1], [H])

    def test_n_embd_of_the_base_must_be_the_adapter_s(self):
        bad = os.path.join(self.dir, "bad.gguf")
        write_base_gguf(bad)
        g = L.Gguf(bad)
        kv = [[k, t, (_raw(t, 12) if k == "qwen35.embedding_length" else raw)] for k, t, raw in g.kv]
        L.write_gguf(bad, kv, [g.tensor(n) for n in g.names])
        p = self.convert("--base-gguf", bad, expect=1)
        self.assertIn("embedding_length", p.stderr)

    def test_a_trunk_without_coda_blocks_is_refused(self):
        short = os.path.join(self.dir, "short.gguf")
        write_base_gguf(short, n_layer=CORE_END)
        p = self.convert("--base-gguf", short, "--mirror-hparams", expect=1)
        self.assertIn("block_count", p.stderr)

    def test_a_foreign_trunk_is_refused(self):
        other = os.path.join(self.dir, "other.gguf")
        write_base_gguf(other, arch="qwen4exp")
        p = self.convert("--base-gguf", other, expect=1)
        self.assertIn("qwen4exp", p.stderr)

    def test_mirror_is_off_by_default(self):
        self.convert("--base-gguf", self.base)
        g = L.Gguf(self.out)
        self.assertTrue(g.has("qwen35.embedding_length"))
        self.assertFalse(g.has("qwen35_loop.embedding_length"))

    def test_verify_only_agrees_with_check(self):
        self.convert("--base-gguf", self.base, "--mirror-hparams")
        p = self.run_tool("--out", self.out, "--verify-only", "--base-gguf", self.base,
                          "--mirror-hparams")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)



class TestTypeTable(unittest.TestCase):
    """The GGML table is the only thing that makes a trunk's tensor offsets and sizes
    readable, and both converters carry a copy of it. A trunk quantized to any of the
    IQ types must not read as a truncated file, so the ids 16..29 are here, and both
    tables must say the same thing: a reader that disagrees with the writer silently
    mis-aligns the data section."""

    def test_both_tools_agree(self):
        import importlib.util
        fx = os.path.join(ROOT, "tools", "loop_adapter_gguf.py")
        spec = importlib.util.spec_from_file_location("fxgg", fx)
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        self.assertEqual(sorted(L.GGML), sorted(B.GGML))
        for tid in sorted(L.GGML):
            self.assertEqual(L.GGML[tid], B.GGML[tid], "ggml type %d differs" % tid)

    def test_the_i_and_iq_types_are_present_with_their_block_sizes(self):
        want = {16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
                19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
                22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
                25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
                29: ("IQ1_M", 256, 56)}
        for tid, w in want.items():
            self.assertEqual(L.GGML.get(tid), w, "ggml type %d" % tid)
        # 0 has no IQ meaning here: Q4_2 and Q4_3 (ids 4, 5) left ggml and stay out
        self.assertNotIn(4, L.GGML)
        self.assertNotIn(5, L.GGML)

    def test_sizes_block_round_up(self):
        self.assertEqual(L.nbytes([256], 23), 136)              # one IQ4_XS block
        with self.assertRaises(L.SpecError):                      # a partial block is a lie
            L.nbytes([300], 23)
        self.assertEqual(L.nbytes([5120], 24), 5120)            # I8 is one byte a value
        self.assertEqual(L.nbytes([5120], 28), 5120 * 8)        # F64
        self.assertEqual(L.nbytes([64, 32], 20), 64 * 32 // 32 * 18)   # IQ4_NL, 32 a block
        self.assertEqual(L.nbytes([7], 25), 14)                 # I16, values not blocks


if __name__ == "__main__":
    unittest.main(verbosity=2)
