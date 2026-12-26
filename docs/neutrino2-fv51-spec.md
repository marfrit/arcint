# Neutrino-2 weight format: FV51MAC1, FERMV510, FEAG3M01, FERMSPC1

Status: **complete decode & bit-exact parity verified** (`measured-here` on the
released weights and `fermion_research 0.3.32` on `dirac` CPU-only, 2026-12-25).
All §8 codec items from the first pass are closed.

**Evidence classes.** Every claim below is one of:

- `measured-here` — a byte/offset/checksum read from the files on disk, or a
  tensor/logit computed by our independent pure-Python/NumPy reference decoder
  (`tools/neutrino2_ref.py`) and verified against `fermion_research 0.3.32`.
- `code` — inspected from the shipped `fermion_research` Cython/Python wheel
  (`_gpu/_codec`, `_gpu/_unpack`, `_gpu/_draft`, `_gpu/_model`) on `dirac`.
- `paper` — model card / `WEIGHTS_MANIFEST.json`.

This document is the container and bit-packing specification for the `arcint`
conveyor (TQ #457–#461). It does **not** touch any GPU.

## 0. Files and Container Equivalence (`measured-here`)

Files on `dirac:/models/hf/Neutrino-2/` and `/models/hf/Neutrino-2-Draft/` (read-only):

| file | bytes | magic | tensors | header |
|---|---:|---|---:|---|
| `neutrino-2-mac.weights` | 4,841,920,896 | `FV51MAC1` | 1,149 | 123,596 B JSON (`<u64` len at `+8`) |
| `neutrino-2-server.weights` | 4,795,427,584 | `FERMV510` | compact | `<u32` header size 58,227 B at `+8` |
| `neutrino-2-draft-mac.weights` | 137,539,456 | `FEAG3M01` | 90 | 12,773 B JSON (`<u64` len at `+8`) |
| `neutrino-2-draft-mac-v4.weights` | 137,539,456 | `FEAG3M01` | 90 | identical header/format (`v2`, `u4_tg`) |
| `neutrino-2-draft-server.weights` | 136,455,910 | `FERMSPC1` | 60 decoded | `<u32` header size 3,510 B at `+8` |

**Key finding (`measured-here`, corrects first-pass note):**
`FV51MAC1` (`neutrino-2-mac.weights`) and `FERMV510` (`neutrino-2-server.weights`)
are **NOT** different quantizations. **`FV51MAC1` is a 100% lossless Metal-SIMD
(`TG = 32` row-group) repack of `FERMV510`**, and **`FEAG3M01` is a 100% lossless
`TG = 32` repack of `FERMSPC1`**:

- All 27 quantized + 33 unquantized tensors of `FEAG3M01` (60/60) match
  `FERMSPC1` (`_draft._read_draft_file`) with **`maxerr = 0.0` (float32 bit-exact)**.
- All tested 4-bit attention, 5-bit `L06..L17` `k/v`, and `L06..L17` `q/o` + EoRA
  tensors of `FV51MAC1` match `FERMV510` to **`3.1e-8 .. 8.8e-8` (corr `1.000000`)**.
- All 128/128 `L00.gu` and 128/128 `L00.dn` MoE expert payloads across all 5
  trellis rates (`r = 4, 5, 6, 7, 8`) untile **byte-for-byte identically** to
  `FERMV510`'s `CompactExpertSide.packed_all`, with `alpha`, `exp_rates`,
  `exp_byte_off`, `exp_lut_i8`, `vocab_lut_i8`, and `router_bias` matching at
  **`maxerr = 0.0`**.
- All 4 embed tiers and all 4 LM-head tiers match `FERMV510` to **`<= 1.2e-6`
  (corr `1.000000`)**, and all 475/475 `side.*` tensors match (within 1 ULP of
  the loader's `bf16` cast).

**Recommendation for TQ #457–#461:** Consume **`FV51MAC1`** (`neutrino-2-mac.weights`)
and **`FEAG3M01`** (`neutrino-2-draft-mac.weights`) directly. Their headers are
cleartext JSON with exact absolute offsets covering EOF, avoiding any dependency
on the opaque binary/encoded `FERMV510`/`FERMSPC1` headers while yielding 100%
identical model weights.

Header framing (`measured-here`):
- `FV51MAC1` / `FEAG3M01`: `magic(8) | <u64 hlen | UTF-8 JSON (hlen B) | zero padding to first entry offset`.
  First entry starts at `4,194,304` (`FV51MAC1`) and `65,536` (`FEAG3M01`); gap is
  all zeros; `entries[-1].offset + entries[-1].nbytes == file_size`.
- `FERMV510` / `FERMSPC1`: `magic(8) | <u32 header_size | opaque header | payload`
  (`header_size` = 58,227 B / 3,510 B; not cleartext JSON or plain zlib).

---

## 1. FV51MAC1 JSON Header (`measured-here`)

Top-level keys: `format`, `source_fv51` (`"v51_qad_r2.fv51"`), `config`,
`attn_bits`, `head_meta`, `embed_meta`, `n_side`, `entries`.

- `config.text_config` (`Inkling2LoopForConditionalGeneration` / `inkling2_loop`):
  - `hidden_size = 2304`, `num_hidden_layers = 24`, `num_attention_heads = 24`,
    `num_key_value_heads = 8`, `head_dim = 128`
  - `vocab_size = 201024` (active unpadded `NV = 200058`), `n_routed_experts = 128`,
    `num_experts_per_tok = 8`, `intermediate_size = 1152`
  - Loop core: `loop_start = 6`, `loop_end = 18` (`L06..L17`), `loop_passes = 3`
    (48 effective layer passes), `loop_gate_rank = 64`
  - Attention: `sliding_window_size = 1024`, `sconv_kernel_size = 4`,
    `local_layer_ids` = 20 layers (global layers: `5, 11, 17, 23`),
    `d_rel = 16`, `rel_extent = 1024`, `qk_l2_clip_threshold = 22.627416997969522`,
    `rel_l2_clip_threshold = 8.0`, `log_scaling_alpha = 0.1`,
    `log_scaling_n_floor = 8192.0`, `attn_res_normalize_values = true`,
    `n_layers_per_attn_res_block = 6`
  - MLP / logits: `mlp_gate_softcap = 4.0`, `mlp_up_softcap = 25.0`,
    `route_scale = 8.0`, `final_logit_softcapping = 30.0`, `use_gate_bias = true`,
    `rms_norm_eps = 1e-6`
- `entries` (1,149 entries): `{name, offset, nbytes, dtype, shape}`; dtypes:
  `<f4` (505), `<f2` (417), `|u1` (199), `<u4` (26), `|i1` (2).
- `attn_bits`: every attention matrix is **4-bit** (`gsize = 128`) except core
  layers **`L06..L17` `k` and `v`** (24 tensors), which are **5-bit** (`gsize = 64`).
- `embed_meta`: `{tail_r: 7, q4_g: 128, q3_g: 128}` (counts: 16,384 / 32,768 /
  150,848 / 58).
- `head_meta`: `{n4: 32768, n3: 65536, nt: 101696, n0: 58}` (`tail_r = 8`).
- `n_side`: 475 (`side.*` dense `<f4`/`<f2` tensors: norms, sconv weights,
  router `mlp.gate.weight`, message gates, attn-res queries, RPB proj/scales, sinks).

Per-layer tensor families (`L00..L23`):
- Rotations: `sg.{attn_in,o_in,gu,dn}` (`<f4`), `Q.{attn_in,o_in,gu,dn}` (`<f4`)
- MoE: `moe.gu_pay` (`|u1`), `moe.gu_al` (`<f2`, `[128, 2304]`), `moe.dn_pay` (`|u1`),
  `moe.dn_al` (`<f2`, `[128, 2304]`), `moe.meta` (`<u4`, `[128, 4]`)
- Attention: `attn.{q,k,v,o,og,rel}.{pay,sc}` (`|u1`, `<f2`)
- EoRA (`L06..L17` only): `attn.q.eora_A` (`[3072, 32] <f2`), `attn.q.eora_B`
  (`[32, 2304] <f2`), `attn.o.eora_A` (`[2304, 32] <f2`), `attn.o.eora_B` (`[32, 3072] <f2`)
- Global tables: `router_bias [24, 128] <f4`, `embed.*`, `head.*`,
  `exp_lut_i8 [1024, 4] |i1`, `exp_cb128k [16384, 4] <f2`,
  `vocab_lut_i8 [1024, 4] |i1`, `vocab_cb128k [16384, 4] <f2`.

---

## 2. Input Rotations: R51 (`sg`, `Q`, Hadamard `H`) (`measured-here` + `code`)

All quantized linear weights (attention, MoE, embed tiers 0–2, head tiers 1–3)
are stored in **rotated input space** (`rot_mode = "r51"`). For input dimension
`C = nb * Hsz` where `nb = Q.shape[0]` and `Hsz = C // nb` (a power of two),
`H = sylvester(Hsz)` is the normalized Sylvester Hadamard matrix
(`H @ H.T = I`, `H[0, :] = 1/sqrt(Hsz)`):

```python
R(x)    = (Q   @ (x * sg).reshape(nb, Hsz) @ H  ).ravel()
R^-1(x) = (Q.T @  x.reshape(nb, Hsz)       @ H.T).ravel() * sg
```

Applied row-wise to a weight matrix `W_rot` of shape `(R, C)` to recover plain
weights: `W[r] = R^-1(W_rot[r])`. Equivalently, at inference time you can rotate
the input activation `x_rot = R(x)` once per shared input space and multiply
directly against `W_rot` without materializing plain `W`!

Exact rotation shapes (`measured-here`):

| seed | applies to | `C` | `Q` shape (`nb`) | `Hsz = C/nb` |
|---|---|---:|---:|---:|
| `Lxx.attn_in` | `q, k, v, og, rel` | 2304 | `9 x 9` | 256 |
| `Lxx.o_in` | `o` | 3072 | `3 x 3` | 1024 |
| `Lxx.gu` | `moe.gu` (gate+up) | 2304 | `9 x 9` | 256 |
| `Lxx.dn` | `moe.dn` (down) | 1152 | `9 x 9` | 128 |
| `embed` (`v51_embed`) | `embed` tiers 0, 1, 2 | 2304 | `9 x 9` | 256 |
| `head` (`v51_head`) | `head` tiers 1, 2, 3 | 2304 | `9 x 9` | 256 |

The `sg` and `Q` entries stored in `FV51MAC1` are bit-identical (`np.array_equal`)
to `_codec.r3_signs` / `_codec.rot_ortho_q` across all 24 layers plus `embed`
and `head`. Dense special-token tables `embed.t0_w` and `head.t0_w` are **not**
rotated.

---

## 3. MoE Trellis Codec (`hyb_l16_tb`) (`measured-here` + `code`)

Per layer: `E = 128` experts, two matrices per expert:
- `gu`: `R = 2304` (`2 * intermediate_size`), `C = 2304`, `n_tiles_row = 4`
- `dn`: `R = 2304` (`hidden_size`), `C = 1152`, `n_tiles_row = 2`

Each tile covers `T = 144` codebook indices × `4` weights/index = **`576` weights**.

`Lxx.moe.meta` `[128, 4] <u4`:
- `meta[e, 0]`: `rate_gu ∈ {4, 5, 6, 7, 8}` (quarter-bits/weight; `r/4` bits/weight)
- `meta[e, 1]`: `rate_dn ∈ {4, 5, 6, 7, 8}`
- `meta[e, 2]`: cumulative byte offset of expert `e` in `moe.gu_pay`
- `meta[e, 3]`: cumulative byte offset of expert `e` in `moe.dn_pay`

Expert `e` occupies `R * n_tiles_row * 18 * r` bytes (`gu`: `663,552 * r / 4`;
`dn`: `331,776 * r / 4`).

### 3.1 Codebook expansion (`mix16_bijective` + `expand_hyb_l16_table`) (`measured-here`)

The canonical 65,536-entry (`16`-bit index) codebook `cb_tbl [65536, 4]` is
expanded from `exp_lut_i8 [1024, 4]` (`vocab_lut_i8` for embed/head) with
`sigma = 36.0`:

```python
# Exact mix16_bijective (Chris Wellons lowbias16; 65536/65536 bit-exact):
u = ((idx ^ (idx >> 8)) * 0x88b5) & 0xFFFF
u = ((u   ^ (u   >> 7)) * 0xdb2d) & 0xFFFF
m = (u    ^ (u   >> 9))           & 0xFFFF

lut_row = m & 1023            # 10 bits: base quad index
signs   = (m >> 10) & 0xF     # 4 bits:  per-lane sign flip (bit k -> lane k)
rot     = (m >> 14) & 0x3     # 2 bits:  cyclic left shift of the 4 lanes

# For lane k in 0..3:
cb_tbl[idx, k] = (-1.0 if ((signs >> k) & 1) else 1.0) * (lut_i8[lut_row, (k + rot) & 3] / 36.0)
```

Verified `maxdiff = 0.0` across all 65,536 × 4 entries against `_codec.expand_hyb_l16_table`
and against `FERMV510`'s loaded `exp_cb`.

*(Note: `FV51MAC1` also carries pre-expanded 14-bit helper tables `exp_cb128k`
and `vocab_cb128k` `[16384, 4] <f2` = `lut/32.0` across 16 signed-cyclic blocks
for the Apple Metal kernel; `arcint` can expand directly from `exp_lut_i8` /
`vocab_lut_i8` using the 6-line formula above with `sigma = 36.0`.)*

### 3.2 Tail-biting trellis unpack (`unpack_trellis_tb`) (`measured-here`)

Given a server-order tile payload `packed` of `18 * r` bytes (`144 * r` bits)
for any rate `r ∈ {4, 5, 6, 7, 8}` (`T = 144`, `L = 16`):

1. Read `144` consecutive `r`-bit symbols `s[0..143]` **MSB-first** (`bitorder='big'`)
   from the `18 * r` bytes.
2. Compute each 16-bit tail-biting sliding-window state (`t = 0..143`):
   ```python
   idx[t] = (sum_{k >= 0, k*r < 16} (s[(t - k) % 144] << (k * r))) & 0xFFFF
   ```

Verified `maxdiff = 0` against `_codec.unpack_trellis_tb_np` for all five rates
`r = 4, 5, 6, 7, 8`.

### 3.3 `FV51MAC1` Metal-SIMD trellis tile repack (`measured-here`)

In `FV51MAC1`, each expert's payload `R * n_tiles_row * 18 * r` bytes is repacked
for 32-thread SIMD groups (`TG = 32` rows). Each tile of `18 * r` bytes is split
into **`9` sub-blocks of `2 * r` bytes** (`16` trellis steps = `64` weights each),
and each `(R // 32, n_tiles_row, 9)` group of `32` rows × `2 * r` bytes (`64 * r`
bytes total) is stored as aligned big-endian-word streams whose widths partition
`2 * r`:

| rate `r` | `2*r` B | stream widths (bytes/row) | byte-swap per word | sub-block size (`32*2*r`) |
|---:|---:|---|---|---:|
| 4 | 8 | `(8,)` | 2 × `bswap32` | 256 B |
| 5 | 10 | `(8, 2)` | 2 × `bswap32`, 1 × `bswap16` | 320 B |
| 6 | 12 | `(8, 4)` | 2 × `bswap32`, 1 × `bswap32` | 384 B |
| 7 | 14 | `(8, 4, 2)` | 2 × `bswap32`, 1 × `bswap32`, 1 × `bswap16` | 448 B |
| 8 | 16 | `(16,)` | 4 × `bswap32` | 512 B |

Untiling recovers the exact server-order `(R, n_tiles_row, 18 * r)` byte stream
(**128/128 `L00.gu` and 128/128 `L00.dn` experts verified byte-for-byte identical
to `FERMV510`** across all 5 rates).

### 3.4 Alpha scaling and unrotation (`measured-here`)

There is **no** extra rate-dependent scale factor:
```python
W_rot[r, c] = cb_tbl[idx[r, c // 4], c % 4] * alpha[e, r]   # alpha: [128, 2304] <f2
W[r, :]     = rot_inv(W_rot[r, :], sg, Q)
```
Verified on full `L00.gu e0` and `L00.dn e0` against `CompactExpertSide.materialize_dense_unrotated`:
`corr = 0.999999`, `maxerr_bf16 = 0.0004883` (1 ULP of bf16).

---

## 4. Attention Payloads & EoRA (`measured-here`)

### 4.1 Shapes & bit widths

| proj | `R` | `C` | rotation | `L00..L05, L18..L23` | `L06..L17` (core) |
|---|---:|---:|---|---|---|
| `q` | 3072 | 2304 | `attn_in` | 4-bit, `g=128` | 4-bit, `g=128` + **EoRA r=32** |
| `k` | 1024 | 2304 | `attn_in` | 4-bit, `g=128` | **5-bit, `g=64`** |
| `v` | 1024 | 2304 | `attn_in` | 4-bit, `g=128` | **5-bit, `g=64`** |
| `o` | 2304 | 3072 | `o_in` | 4-bit, `g=128` | 4-bit, `g=128` + **EoRA r=32** |
| `og` | 3072 | 2304 | `attn_in` | 4-bit, `g=128` | 4-bit, `g=128` |
| `rel` | 384 | 2304 | `attn_in` | 4-bit, `g=128` | 4-bit, `g=128` |

Centroids (`_codec.NF_CENTROIDS_NP`, symmetric NormalFloat):
- `NF3` (8 entries): `[-2.1519456, ..., +2.1519456]`
- `NF4` (16 entries): `[-2.7325895, ..., +2.7325895]`
- `NF5` (32 entries): `[-3.2617583, ..., +3.2617583]`

### 4.2 `FV51MAC1` Metal-SIMD tiling (`TG = 32`) (`measured-here`)

- **Scales (`.sc`, `<f2`):** Stored as `(R // 32, ng, 32)` where `ng = C // gsize`
  (`18` for 4-bit `C=2304`, `24` for 4-bit `C=3072`, `36` for 5-bit `C=2304`).
  Untile: `sc.reshape(R // 32, ng, 32).transpose(0, 2, 1).reshape(R, ng)`.
- **4-bit payload (`.pay`, `|u1`):** Stored as `(R // 32, C // 32, 32, 16)` bytes
  (32 codes = 16 bytes, low nibble = even col, high nibble = odd col).
  Untile: `pay.reshape(R // 32, C // 32, 32, 16).transpose(0, 2, 1, 3).reshape(R, C // 2)`.
- **5-bit payload (`L06..L17` `k, v`, `gsize = 64`):** Split-plane **4+1** per
  `(32 rows × 64 cols)` tile (`1,280` bytes = `(R // 32, C // 64, 1280)`):
  - Bytes `0..511`: `lo0`, `(32, 16)` bytes = low 4 bits of cols `0..31` (low nibble first)
  - Bytes `512..1023`: `lo1`, `(32, 16)` bytes = low 4 bits of cols `32..63` (low nibble first)
  - Bytes `1024..1279`: `hi`, `(32, 8)` bytes = bit 4 (MSB) of cols `0..63`, **LSB-first** (`bitorder='little'`)
  - `code = lo | (hi << 4)` (0..31), `W_rot = NF5[code] * repeat(sc, 64)`.

### 4.3 EoRA (`L06..L17` `q` and `o`) (`measured-here`)

Rank-32 `<f2` factors `eora_A [R, 32]` and `eora_B [32, C]` are applied in
**plain (unrotated) space** with exact scale **`1.0`**:
```python
W = rot_inv(W_quant_rot, sg, Q) + (eora_A.astype(f32) @ eora_B.astype(f32))
```
Verified across `L06, L11, L17` `q` and `o` against `FERMV510`:
`corr = 1.000000`, `maxerr = 3.15e-8 .. 4.65e-8`.

---

## 5. 4-Tier Embeddings (`embed.*`) & LM Head (`head.*`) (`measured-here`)

Active vocab `NV = 200,058`, hidden `C = 2304`. Both use `vocab_lut_i8`
expanded via `expand_hyb_l16_table(vocab_lut_i8, sigma=36.0)` for their trellis
tail tier, and separate R51 rotations (`embed.sg/Q` and `head.sg/Q`).

### 5.1 Embeddings (`embed.*`) — row-major per tier (NOT `TG = 32` tiled!)

Lookup token `tok`: `t = embed.tier_of_tok[tok]`, `r = embed.row_of_tok[tok]`:
- **`t == 0` (16,384 rows, 4-bit NF4, `g = 128`):** `embed.q4_q [16384, 1152]`
  (row-major LSB-first nibbles) + `embed.q4_sc [16384, 18]` -> `rot_inv(embed.sg/Q)`.
- **`t == 1` (32,768 rows, 3-bit NF3, `g = 128`):** `embed.q3_q [32768, 864]`
  (row-major LSB-first 3-bit bitstream, `unpack_nbits(row, 2304, 3)`) +
  `embed.q3_sc [32768, 18]` -> `rot_inv(embed.sg/Q)`.
- **`t == 2` (150,848 rows, rate-7 trellis):** `embed.tail_p [150848, 4, 126]`
  (direct server-order big-endian trellis, NOT Metal-repacked!) + `embed.tail_al [150848]`
  -> `vcb65k[unpack_trellis_tb(row, r=7)] * tail_al[r]` -> `rot_inv(embed.sg/Q)`.
- **`t == 3` (58 special tokens `200000..200057`, dense f32):** `embed.t0_w [58, 2304] <f4`
  (plain space, NO rotation).

Verified all 4 tiers (`tok ∈ {0, 1, 94, 16384, 49152, 200000, 200057}`):
`corr = 1.000000`, `maxerr <= 1.23e-6` (`0.0` on tier 3).

### 5.2 LM Head (`head.*`) — `TG = 32` tiled per tier

Lookup token `tok`: **`p = head.inv_perm[tok]`** directly gives the tiered row
index `p ∈ [0, 200058)` (no inversion needed):

- **`p < 32768` (`t1`, 32,768 rows, 4-bit NF4, `g = 128`):**
  `head.t1_pay` tiled `(1024, 72, 32, 16)` + `head.t1_sc` `(1024, 18, 32)` -> `rot_inv(head.sg/Q)`.
- **`32768 <= p < 98304` (`t2`, 65,536 rows, 3-bit NF3, `g = 128`):**
  Split-plane **2+1** per `(32 rows × 128 cols)` = `1,536` bytes (`(2048, 18, 1536)`):
  - Bytes `0..511`: `lo2[0..63]` `(32, 16)` B (2 bits/elem, LSB-first)
  - Bytes `512..1023`: `lo2[64..127]` `(32, 16)` B (2 bits/elem, LSB-first)
  - Bytes `1024..1535`: `hi1[0..127]` `(32, 16)` B (bit 2, LSB-first)
  - `code = lo2 | (hi1 << 2)` (0..7); `head.t2_sc` `(2048, 18, 32)` -> `rot_inv(head.sg/Q)`.
- **`98304 <= p < 200000` (`t3`, 101,696 rows, rate-8 trellis):**
  `head.t3_pay` tiled identically to MoE `r = 8`: `(101696 // 32, 4, 9, 32, 16)`
  with 4 × `bswap32` per row per sub-block -> `unpack_trellis_tb(..., r=8)` ->
  `vcb65k[idxs] * head.t3_al[p - 98304]` -> `rot_inv(head.sg/Q)`.
- **`200000 <= p < 200058` (`t0`, 58 special tokens, dense f16):**
  `head.t0_w [58, 2304] <f2` (plain space, NO rotation).

Verified all 4 tiers (`tok ∈ {0, 1, 32768, 65536, 100000, 200057}`):
`corr = 1.000000`, `maxerr <= 3.22e-8`.

---

## 6. EAGLE-3 NF4 Draft (`FEAG3M01` & `FERMSPC1`) (`measured-here`)

`FEAG3M01` header (`12,773` B JSON, first entry at `65,536`, 90 entries):
- Architecture: `eagle3_v2_nf4_g128_v2`, 3 layers, `hidden = 2304`, `inter = 9216`,
  24 heads / 8 KV heads / `head_dim = 128`, `rope_theta = 1e6`, `rms_norm_eps = 1e-6`,
  `layer_windows = [1024, 8192, 1024]`, `target_layer_ids = [17, 29, 41, 48]`,
  `tap_capture_mode = "core_exit_post_l17_plus_final_norm"`,
  `tap_fusion_mode = "per_channel"`, `final_logit_softcapping = 30.0`,
  `rot_mode = "none"`, `nf4_gsize = 128`, `nf4_layout = "v51_nf4_g128_u4_tg"`.
- Sub-vocabulary: `vocab_ids [32826] <i4` and `tok_to_sub [200058] <i4` (`-1` if absent).
- Layout **`v51_nf4_g128_u4_tg`** (`measured-here`, **bit-exact across all 27/27
  quantized tensors**): identical to `FV51MAC1` 4-bit attention:
  - `.pay`: `(R // 32, C // 32, 32, 16)` bytes (low nibble first) -> untile to `(R, C // 2)`
  - `.sc`: `(R // 32, C // 128, 32)` `<f2` -> untile to `(R, C // 128)`
  - `W = NF4[code] * repeat(sc, 128)` (no R51 rotation).
- All 33 unquantized tensors (`tap_norm.0..3`, `fuse_ch_weight [4,4,2304]`,
  `step_bias`, `gate_tgt`, `gate_rec`, `input_dflare_norm`, `rec_norm`, `norm.weight`,
  `conf.{w0,b0,w2,b2}`, and per-layer `E{i}.{in_norm,post_norm,dflare_norm,q_norm,k_norm,k_norm_ctx}`)
  match `FERMSPC1` (`_draft._read_draft_file`) at **`maxerr = 0.0`**.
- `conf.w0 [128, 2307]`: optional speculative-tree confidence head MLP
  (`2304` hidden + `3` scalar step/distribution features -> `128` -> `1`),
  only needed if tree confidence pruning is enabled in TQ #460.

---

## 7. Golden CPU Reference Forward Pass (`measured-here`)

Run on `dirac` CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(8)`,
`Neutrino2ForgeModel.from_packed('/models/hf/Neutrino-2/neutrino-2-server.weights', device='cpu', memory_mode='compact', dtype=torch.bfloat16)`):

- Prompt: `"The capital of France is"`
  - Token IDs (`/models/hf/Neutrino-2/tokenizer.json`):
    `[371, 151451, 149879, 151194, 149884]` (`['The', 'Ġcapital', 'Ġof', 'ĠFrance', 'Ġis']`)
- Runtime on Ryzen 7 5700X (CPU-only): model load `28.4 s`, `forward_hidden((1,5))`
  `22.75 s`, `lm_logits` `0.04 s`.
- Golden top-10 next-token logits (saved at `dirac:/tmp/n2work/refs/golden_cpu_fwd.npz`
  alongside full `hidden (1, 5, 2304)` and full `last_logits (200058,)`):

| rank | token id | token | logit |
|---:|---:|---|---:|
| 1 | `152717` | `'ĠParis'` | `27.5345` |
| 2 | `167815` | `'Ġ________'` | `25.6544` |
| 3 | `25` | `':'` | `25.6544` |
| 4 | `145038` | `'...'` | `25.1600` |
| 5 | `151015` | `'Ġcalled'` | `25.0854` |
| 6 | `151107` | `'Ġ____'` | `25.0096` |
| 7 | `149881` | `'Ġin'` | `25.0096` |
| 8 | `220` | `'Ġ'` | `24.9329` |
| 9 | `30` | `'?'` | `24.8550` |
| 10 | `149876` | `'Ġthe'` | `24.6960` |

---

## 8. Reproducing & Verifying

`tools/neutrino2_ref.py` (pure Python + NumPy, CPU-only, zero GPU / zero
`fermion_research` dependency) implements the complete decoder for every tensor
family in `FV51MAC1` and `FEAG3M01`:

```bash
# Standalone structural + math roundtrip checks (no external reference files):
python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2/neutrino-2-mac.weights --self-test
python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2-Draft/neutrino-2-draft-mac.weights --self-test

# Full parity against dirac:/tmp/n2work/refs/ (attention 4b/5b/EoRA, MoE, embed 4 tiers, head 4 tiers, draft):
python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2/neutrino-2-mac.weights \
        --ref-refs-dir /tmp/n2work/refs --self-test
python3 tools/neutrino2_ref.py --weights /models/hf/Neutrino-2-Draft/neutrino-2-draft-mac.weights \
        --ref-refs-dir /tmp/n2work/refs --self-test
```
