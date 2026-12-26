#!/usr/bin/env python3
"""Deterministic writer for the tiny 'nanbeige' GGUF fixtures (tests/test_nanbeige.cpp).

TQ #470: the pin's looped trunk (src/models/nanbeige.cpp, contrib/llama.cpp 0618) is tested
against files this script writes - all-f32, two physical blocks, four query heads over two KV
heads, head dim 16, 260 vocabulary rows (the first 256 are the gpt-2 bytes 0..255 under their
hex names, the last four the special tokens). Every tensor name and shape is the one
load_arch_tensors' create_tensor calls ask for, and the KV keys are the ones the real
Nanbeige4.3-3B-Q4_K_M.gguf carries (checked key by key against it, `code`).

Two files come out of one run:

  <out>.gguf   the model, GGUF v3, alignment 32 (the pin's loader default)
  <out>.ref    the same weights as flat f32 plus the loop metadata (magic "NBREF1v1"), for the
               test's reference implementation of the looped graph - embed, then loops x blocks
               of attention + ffn over shared weights, output_norm at the end of every loop when
               skip_loop_final_norm is false or absent, once after the last loop when true
               (src/models/nanbeige.cpp's graph, checked against modeling_nanbeige.py)

The weights are a deterministic mix of the tensor name (crc32) and the element index, so a
fixture is byte-reproducible across runs and hosts, and the reference and the engine read the
same numbers. No numpy, no third-party imports: stdlib only, like the other tools/ writers.
"""

import argparse
import struct
import zlib

# The fixture geometry. Small on purpose: the test's reference recomputes the whole graph on
# the CPU, and the point is the loop semantics, not the size.
N_EMBD = 64
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 16
N_FF = 128
N_PHYS = 2
N_VOCAB = 260
CONTEXT_LENGTH = 512
ALIGN = 32

# GGUF value types (ggml/include/gguf.h); ggml tensor type F32
T_U32, T_I32, T_F32, T_BOOL, T_STRING, T_ARRAY = 4, 5, 6, 7, 8, 9
GGML_F32 = 0

SPECIALS = ["<|endoftext|>", "<|startoftext|>", "<|unk|>", "<|pad|>"]
EOS_ID, BOS_ID, UNK_ID, PAD_ID = 256, 257, 258, 259


def token_strings():
    return ["<0x%02X>" % i for i in range(256)] + SPECIALS


def token_types():
    return [1] * 256 + [3, 3, 3, 3]  # 1 = NORMAL, 3 = CONTROL


def fill(name, n, center, spread):
    """Deterministic values in [center - spread, center + spread], a mix of the name and index."""
    seed = zlib.crc32(name.encode()) & 0xFFFFFFFF
    out = []
    for i in range(n):
        h = (seed + (i + 1) * 2654435761) & 0xFFFFFFFF
        h = (h ^ ((h >> 13) * 2246822519)) & 0xFFFFFFFF
        u = (h & 0xFFFFFF) / float(0x1000000)
        out.append(center + (u * 2.0 - 1.0) * spread)
    return out


def tensor_list(n_phys):
    """(name, dims fastest-varying first, values) in load order - the shapes are the ones
    nanbeige.cpp's create_tensor calls pass, and GGUF stores them in that same order (checked
    against the real file's token_embd.weight [n_embd, n_vocab])."""
    nq = N_HEAD * HEAD_DIM
    nkv = N_HEAD_KV * HEAD_DIM
    ts = [
        ("token_embd.weight", [N_EMBD, N_VOCAB], fill("token_embd.weight", N_EMBD * N_VOCAB, 0.0, 0.06)),
        ("output_norm.weight", [N_EMBD], fill("output_norm.weight", N_EMBD, 1.0, 0.05)),
    ]
    for b in range(n_phys):
        p = "blk.%d." % b
        ts += [
            (p + "attn_norm.weight", [N_EMBD], fill(p + "attn_norm.weight", N_EMBD, 1.0, 0.05)),
            (p + "attn_q.weight", [N_EMBD, nq], fill(p + "attn_q.weight", N_EMBD * nq, 0.0, 0.06)),
            (p + "attn_k.weight", [N_EMBD, nkv], fill(p + "attn_k.weight", N_EMBD * nkv, 0.0, 0.06)),
            (p + "attn_v.weight", [N_EMBD, nkv], fill(p + "attn_v.weight", N_EMBD * nkv, 0.0, 0.06)),
            (p + "attn_output.weight", [nq, N_EMBD], fill(p + "attn_output.weight", nq * N_EMBD, 0.0, 0.06)),
            (p + "ffn_norm.weight", [N_EMBD], fill(p + "ffn_norm.weight", N_EMBD, 1.0, 0.05)),
            (p + "ffn_gate.weight", [N_EMBD, N_FF], fill(p + "ffn_gate.weight", N_EMBD * N_FF, 0.0, 0.06)),
            (p + "ffn_up.weight", [N_EMBD, N_FF], fill(p + "ffn_up.weight", N_EMBD * N_FF, 0.0, 0.06)),
            (p + "ffn_down.weight", [N_FF, N_EMBD], fill(p + "ffn_down.weight", N_FF * N_EMBD, 0.0, 0.06)),
        ]
    return ts


def write(loops, skip, n_phys):
    """Returns (gguf_bytes, ref_bytes). loops: int or None (key absent); skip: bool or None."""
    entries = []  # (key, type_id, payload_bytes) - the KV section, in order

    def e_str(k, v):
        b = v.encode()
        entries.append((k, T_STRING, struct.pack("<Q", len(b)) + b))

    def e_u32(k, v):
        entries.append((k, T_U32, struct.pack("<I", v)))

    def e_f32(k, v):
        entries.append((k, T_F32, struct.pack("<f", v)))

    def e_bool(k, v):
        entries.append((k, T_BOOL, struct.pack("<B", 1 if v else 0)))

    def e_arr(k, t, payloads):
        body = struct.pack("<IQ", t, len(payloads)) + b"".join(payloads)
        entries.append((k, T_ARRAY, body))

    f32 = lambda v: struct.pack("<f", v)
    u32 = lambda v: struct.pack("<I", v)
    st = lambda v: struct.pack("<Q", len(v.encode())) + v.encode()

    e_str("general.architecture", "nanbeige")
    e_str("general.name", "nanbeige-fixture")
    e_u32("general.file_type", 0)  # ALL_F32
    e_u32("nanbeige.context_length", CONTEXT_LENGTH)
    e_u32("nanbeige.block_count", n_phys)
    e_u32("nanbeige.embedding_length", N_EMBD)
    e_u32("nanbeige.feed_forward_length", N_FF)
    e_u32("nanbeige.attention.head_count", N_HEAD)
    e_u32("nanbeige.attention.head_count_kv", N_HEAD_KV)
    e_f32("nanbeige.rope.freq_base", 10000.0)
    e_f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5)
    e_u32("nanbeige.attention.key_length", HEAD_DIM)
    e_u32("nanbeige.attention.value_length", HEAD_DIM)
    e_u32("nanbeige.vocab_size", N_VOCAB)
    e_u32("nanbeige.rope.dimension_count", HEAD_DIM)
    if loops is not None:
        e_u32("nanbeige.num_loops", loops)
    if skip is not None:
        e_bool("nanbeige.skip_loop_final_norm", skip)
    e_str("tokenizer.ggml.model", "llama")  # SPM: the real file's model, no merges key needed
    e_str("tokenizer.ggml.pre", "default")
    e_bool("tokenizer.ggml.add_space_prefix", True)
    e_str("tokenizer.ggml.metaspace.prepend_scheme", "first")
    e_arr("tokenizer.ggml.tokens", T_STRING, [st(t) for t in token_strings()])
    e_arr("tokenizer.ggml.scores", T_F32, [f32(0.0)] * N_VOCAB)
    e_arr("tokenizer.ggml.token_type", T_I32, [u32(t) for t in token_types()])  # the loader wants INT32
    e_u32("tokenizer.ggml.bos_token_id", BOS_ID)
    e_u32("tokenizer.ggml.eos_token_id", EOS_ID)
    e_u32("tokenizer.ggml.unknown_token_id", UNK_ID)
    e_u32("tokenizer.ggml.padding_token_id", PAD_ID)
    e_bool("tokenizer.ggml.add_bos_token", False)
    e_bool("tokenizer.ggml.add_eos_token", False)

    kv = bytearray()
    for k, t, payload in entries:
        kb = k.encode()
        kv.extend(struct.pack("<Q", len(kb)))
        kv.extend(kb)
        kv.extend(struct.pack("<I", t))
        kv.extend(payload)

    tensors = tensor_list(n_phys)
    ti = bytearray()
    data = bytearray()
    offset = 0
    for name, dims, vals in tensors:
        nb = name.encode()
        ti.extend(struct.pack("<Q", len(nb)))
        ti.extend(nb)
        ti.extend(struct.pack("<I", len(dims)))
        for d in dims:
            ti.extend(struct.pack("<Q", d))  # n_dims uint64s, no padding - the loader reads exactly n_dims
        ti.extend(struct.pack("<IQ", GGML_F32, offset))
        for v in vals:
            data.extend(struct.pack("<f", v))
        offset += len(vals) * 4
        while len(data) % ALIGN:
            data.append(0)  # every tensor starts aligned, as the pin's writer lays them out

    out = bytearray(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, len(tensors), len(entries)))
    out.extend(kv)
    out.extend(ti)
    while len(out) % ALIGN:
        out.append(0)  # the data section starts on the alignment boundary (GGUF_DEFAULT_ALIGNMENT)
    out.extend(data)

    # The reference sidecar: the same numbers, flat, in load order, plus the loop metadata the
    # test's reference graph reads (the engine reads them from the GGUF; the test compares the
    # two routes to the same logits).
    ref = bytearray(b"NBREF1v1")  # 8 clean ASCII bytes; the test reads exactly these
    eff_loops = 1 if loops is None else loops
    ref.extend(struct.pack("<9Iff", eff_loops, 1 if skip else 0, n_phys, N_EMBD, N_HEAD, N_HEAD_KV,
                           HEAD_DIM, N_FF, N_VOCAB, 1e-5, 10000.0))
    for _, _, vals in tensors:
        for v in vals:
            ref.extend(struct.pack("<f", v))
    return bytes(out), bytes(ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output .gguf path; the .ref sidecar lands beside it")
    ap.add_argument("--loops", type=int, default=2, help="nanbeige.num_loops (default 2)")
    ap.add_argument("--skip-norm", choices=["absent", "false", "true"], default="absent",
                    help="nanbeige.skip_loop_final_norm (default: key absent, the engine's false)")
    ap.add_argument("--bare", action="store_true", help="omit num_loops and skip_loop_final_norm entirely")
    ap.add_argument("--phys", type=int, default=N_PHYS, help="physical blocks (default 2)")
    args = ap.parse_args()

    loops = None if args.bare else args.loops
    skip = None if args.bare else (None if args.skip_norm == "absent" else args.skip_norm == "true")
    gguf, ref = write(loops, skip, args.phys)
    with open(args.out, "wb") as f:
        f.write(gguf)
    refpath = args.out[:-5] + ".ref" if args.out.endswith(".gguf") else args.out + ".ref"
    with open(refpath, "wb") as f:
        f.write(ref)
    print("wrote %s (%d bytes) and %s (%d bytes)" % (args.out, len(gguf), refpath, len(ref)))


if __name__ == "__main__":
    main()