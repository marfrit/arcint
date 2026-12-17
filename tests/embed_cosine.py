#!/usr/bin/env python3
r"""Row-by-row cosine comparison of two embedding servers.

Sends the same strings to a reference server and an arm, one request per side,
reads `data[i].embedding`, and prints a table of row, character length, and
cosine similarity.  The summary line is min, mean, and PASS/FAIL against
`--min` (default 0.999).  Exits non-zero below the minimum or on any HTTP,
shape, or sanity error.

The 20-string default set (fixed, synthetic) is the born smoke: short English,
multilingual (German, French, Russian, Chinese, Japanese, Arabic), numeric,
code-like, long text (~2k chars), edge cases (empty, single char, whitespace,
newlines, emoji, URL).  The born leg runs this tool against the two real
servers with `--min 0.95` (the editorial gate for an untrained checkpoint) and
reports the table.  The born report cites that run, not the tool alone.

The tool checks: `usage.prompt_tokens` present and > 0, `object == "list"`,
`data` length == input length, embedding length equal on both sides, and the
L2 norm of the arm's vectors within 1e-6 of 1.0 (reported; gated only with
`--norm-gate`).  A server that ignores `--dimensions` is warned; a
`--encoding-format base64` mode decodes base64-encoded float32 little-endian
data and compares the same way.

USAGE

    tests/embed_cosine.py REF_URL ARM_URL REF_MODEL ARM_MODEL [--min FLOAT]
        [--inputs FILE] [--encoding-format {float,base64}]
        [--dimensions N] [--norm-gate] [--timeout SECONDS]

The four positional arguments are required.  `--inputs` names a file with one
string per line; without it the built-in 20-string set is sent.  The model
names are the strings the servers know (not a path).
"""
import argparse
import base64
import json
import struct
import sys
import urllib.error
import urllib.request

import numpy as np

# --------------------------------------------------------------- default inputs
DEFAULT_INPUTS = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "Guten Morgen, wie geht es Ihnen?",
    "Bonjour le monde, comment ça va?",
    "Привет, как дела? Сегодня хорошая погода.",
    "你好，世界！今天天气不错。",
    "こんにちは、世界！今日はいい天気ですね。",
    "مرحبا بالعالم. كيف حالك اليوم؟",
    "1234567890 9876543210 5551234567",
    "function foo(x: number): number { return x * x; }",
    "SELECT id, name FROM users WHERE active = 1 ORDER BY created DESC LIMIT 10;",
    "import torch; x = torch.randn(4, 64); y = torch.nn.functional.relu(x)",
    "https://example.com/path/to/resource?q=search&lang=en",
    "",
    "x",
    "   ",
    "Line one.\nLine two.\n\nLine four.",
    "🎉🌟✨ Hello with emoji! 🚀💻🌍",
    "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles and by opposing end them.",
    "a" * 2000,
]


# -------------------------------------------------------------------- helpers
def _cosine(a, b):
    """Cosine similarity between two equal-length float vectors. Returns a
    float; numpy's float64 dot avoids accumulator drift."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _l2_norms(embeddings):
    """Per-vector L2 norms of an [N, D] float array, as a numpy f64 vector."""
    v = np.asarray(embeddings, dtype=np.float64)
    return np.linalg.norm(v, axis=1)


def _decode_base64(data):
    """Decode a list of base64-encoded float32 little-endian strings to a
    numpy [N, D] f32 array.  Raises ValueError on any decode or length
    mismatch."""
    decoded = []
    dim = None
    for i, s in enumerate(data):
        raw = base64.b64decode(s)
        if len(raw) % 4 != 0:
            raise ValueError(f"data[{i}]: base64 length {len(raw)} is not a multiple of 4")
        vec = np.frombuffer(raw, dtype="<f4").copy()
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise ValueError(
                f"data[{i}]: embedding length {len(vec)} != {dim} (first row)")
        decoded.append(vec)
    return np.stack(decoded)


# --------------------------------------------------------------- server call
def _post_json(url, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, body,
                                 {"Content-Type": "application/json",
                                  "Authorization": "Bearer none"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except (json.JSONDecodeError, Exception):
            body = {"error": {"message": str(e)}}
        return e.code, body
    except urllib.error.URLError as e:
        raise SystemExit(f"ERROR: cannot reach {url}: {e.reason}") from e
    except (ConnectionRefusedError, ConnectionResetError, TimeoutError) as e:
        raise SystemExit(f"ERROR: cannot reach {url}: {e}") from e


def _fetch(url, model, inputs, encoding_format, dimensions, timeout):
    """POST /v1/embeddings, return the parsed response JSON.  Raises
    SystemExit on HTTP/shape errors with a message that names the side."""
    payload = {"input": list(inputs), "model": model,
               "encoding_format": encoding_format}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    code, resp = _post_json(url.rstrip("/") + "/v1/embeddings", payload, timeout)
    if code != 200:
        detail = resp.get("error", {}).get("message", str(resp))
        raise SystemExit(f"ERROR: {url} returned HTTP {code}: {detail}")
    if resp.get("object") != "list":
        raise SystemExit(f"ERROR: {url}: object is {resp.get('object')!r}, expected 'list'")
    data = resp.get("data")
    if not isinstance(data, list):
        raise SystemExit(f"ERROR: {url}: data is not a list (got {type(data).__name__})")
    if len(data) != len(inputs):
        raise SystemExit(f"ERROR: {url}: data length {len(data)} != input length {len(inputs)}")
    usage = resp.get("usage") or {}
    pt = usage.get("prompt_tokens", 0)
    if not isinstance(pt, int) or pt <= 0:
        raise SystemExit(f"ERROR: {url}: usage.prompt_tokens is missing or <= 0 (got {pt!r})")
    return resp


def _read_embeddings(resp, encoding_format, side_label):
    """Extract embedding array [N, D] from a server response.  Raises
    SystemExit on any shape or decode error."""
    data = resp["data"]
    if encoding_format == "float":
        try:
            emb = np.array([d["embedding"] for d in data], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as e:
            raise SystemExit(f"ERROR: {side_label}: cannot read float embeddings: {e}")
    elif encoding_format == "base64":
        try:
            emb_strs = [d["embedding"] for d in data]
        except (KeyError, TypeError) as e:
            raise SystemExit(f"ERROR: {side_label}: cannot read base64 embeddings: {e}")
        try:
            emb = _decode_base64(emb_strs)
        except (ValueError, base64.binascii.Error) as e:
            raise SystemExit(f"ERROR: {side_label}: base64 decode failed: {e}")
    else:
        raise SystemExit(f"ERROR: unsupported encoding_format {encoding_format!r}")
    if emb.ndim != 2:
        raise SystemExit(f"ERROR: {side_label}: expected 2D embedding array, got shape {emb.shape}")
    return emb


# -------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref_url", help="reference server base URL")
    ap.add_argument("arm_url", help="arm server base URL")
    ap.add_argument("ref_model", help="model name for the reference server")
    ap.add_argument("arm_model", help="model name for the arm server")
    ap.add_argument("--min", type=float, default=0.999,
                    help="minimum cosine for PASS (default 0.999)")
    ap.add_argument("--inputs", help="file with one input string per line")
    ap.add_argument("--encoding-format", choices=["float", "base64"],
                    default="float",
                    help="encoding format for the embedding request (default float)")
    ap.add_argument("--dimensions", type=int, default=None,
                    help="optional dimensions parameter (warned if a server ignores it)")
    ap.add_argument("--norm-gate", action="store_true",
                    help="also fail (non-zero exit) if any arm vector L2 norm deviates")
    ap.add_argument("--timeout", type=int, default=60,
                    help="HTTP timeout in seconds (default 60)")
    args = ap.parse_args(argv)

    # --- inputs
    if args.inputs:
        with open(args.inputs, encoding="utf-8") as f:
            inputs = [line.rstrip("\n") for line in f]
    else:
        inputs = list(DEFAULT_INPUTS)

    if len(inputs) < 2:
        raise SystemExit("ERROR: need at least 2 input strings")

    # --- fetch
    fmt = args.encoding_format
    ref_resp = _fetch(args.ref_url, args.ref_model, inputs, fmt,
                      args.dimensions, args.timeout)
    arm_resp = _fetch(args.arm_url, args.arm_model, inputs, fmt,
                      args.dimensions, args.timeout)

    dim_ref = ref_resp.get("dimensions") or ref_resp.get("dim")
    dim_arm = arm_resp.get("dimensions") or arm_resp.get("dim")
    if args.dimensions is not None:
        if dim_ref is not None and dim_ref != args.dimensions:
            print(f"WARNING: reference server returned dim {dim_ref}, not the requested "
                  f"{args.dimensions}")
        if dim_arm is not None and dim_arm != args.dimensions:
            print(f"WARNING: arm server returned dim {dim_arm}, not the requested "
                  f"{args.dimensions}")

    # --- read embeddings
    ref_emb = _read_embeddings(ref_resp, fmt, "reference")
    arm_emb = _read_embeddings(arm_resp, fmt, "arm")

    dim_actual = arm_emb.shape[1]
    if ref_emb.shape[1] != dim_actual:
        raise SystemExit(f"ERROR: embedding dimension mismatch: reference {ref_emb.shape[1]}, "
                         f"arm {dim_actual}")
    if args.dimensions is not None and dim_actual != args.dimensions:
        print(f"NOTE: requested dimensions={args.dimensions}, got dim={dim_actual}; "
              f"the server may not support --dimensions")

    # --- norms (arm side only)
    norms = _l2_norms(arm_emb)
    norm_ok = bool(np.all(np.abs(norms - 1.0) < 1e-6))
    norm_dev = float(np.max(np.abs(norms - 1.0)))
    if not norm_ok:
        # list offending rows inline
        bad = np.where(np.abs(norms - 1.0) >= 1e-6)[0]
        bad_detail = ", ".join(f"{i}: {norms[i]:.8f}" for i in bad[:8])
        if len(bad) > 8:
            bad_detail += f", ... ({len(bad)} total)"
        print(f"WARNING: arm L2 norms deviate from 1.0 (max deviation {norm_dev:.2e}): "
              f"rows {bad_detail}")

    # --- per-row cosine
    cosines = np.array([_cosine(ref_emb[i], arm_emb[i]) for i in range(len(inputs))],
                       dtype=np.float64)

    print(f"model: ref={args.ref_model}  arm={args.arm_model}  "
          f"dim={dim_actual}  encoding={fmt}  rows={len(inputs)}")
    print(f"{'row':>4s}  {'len':>5s}  {'cosine':>10s}")
    for i, (s, c) in enumerate(zip(inputs, cosines)):
        print(f"{i:4d}  {len(s):5d}  {c:10.8f}")

    c_min = float(cosines.min())
    c_mean = float(cosines.mean())
    passed = c_min >= args.min
    verdict = "PASS" if passed else "FAIL"
    print(f"min={c_min:.8f}  mean={c_mean:.8f}  max_norm_dev={norm_dev:.2e}  "
          f"threshold={args.min}  -> {verdict}")

    fails = 0
    if not passed:
        fails += 1
        print(f"FAIL: min cosine {c_min:.8f} below threshold {args.min}")

    if args.norm_gate and not norm_ok:
        fails += 1
        print(f"FAIL: arm L2 norms deviate (max {norm_dev:.2e}), --norm-gate is set")

    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()