#!/usr/bin/env python3
"""Device-free tests for tests/embed_cosine.py with in-process HTTP servers.

The servers serve a fixed /v1/embeddings shape with deterministic embeddings
per input index, so the tool can be called as a subprocess without a real
model. The six test cases:

1. identical vectors -> PASS at 0.999 with mean 1.0
2. perturbed vectors (cos ~0.98) -> FAIL below 0.999 and non-zero exit
3. short data (fewer embeddings than inputs) -> non-zero exit with the reason
4. missing usage -> non-zero exit
5. base64 roundtrip decodes to the same floats -> PASS
6. bad object field -> non-zero exit
"""
import base64
import http.server
import json
import math
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tests" / "embed_cosine.py"

DIM = 64


# --------------------------------------------------------------- deterministic vectors
def _vec_for_string(s, index):
    """A deterministic float32 unit vector of length DIM, seeded by index."""
    rng = np.random.RandomState(index * 137 + 1)
    v = rng.randn(DIM).astype(np.float64)
    v /= np.linalg.norm(v)
    return v.astype(np.float32)


def _perturb(vec, cosine_target=0.98):
    """Return a unit vector whose cosine with `vec` is approximately
    `cosine_target`.  Generates a random direction orthogonal to vec and
    blends.  Deterministic for the same input (seeded by the raw bytes)."""
    rng = np.random.RandomState(
        abs(hash(vec.tobytes())) % (2 ** 31))
    noise = rng.randn(len(vec)).astype(np.float64)
    # remove projection onto vec
    noise -= np.dot(noise, vec) * vec
    n = np.linalg.norm(noise)
    if n < 1e-30:
        noise = np.eye(len(vec))[1]
        noise -= np.dot(noise, vec) * vec
        noise /= np.linalg.norm(noise)
    else:
        noise /= n
    alpha = math.sqrt(1.0 / (cosine_target * cosine_target) - 1.0)
    out = vec.astype(np.float64) + alpha * noise
    out /= np.linalg.norm(out)
    return out.astype(np.float32)


# --------------------------------------------------------------- test server
class _EmbedServer(http.server.BaseHTTPRequestHandler):
    """A tiny /v1/embeddings server for testing the cosine tool.

    Class-level attributes control the response:
    perturb: if True, perturb vectors to cosine ~0.98
    fail_mode: None, "short_data", "missing_usage", "bad_object"
    base64: if True, return base64-encoded embeddings
    """

    perturb = False
    fail_mode = None
    base64 = False

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        inputs = body.get("input", [])

        embs = [_vec_for_string(s, i) for i, s in enumerate(inputs)]
        if self.perturb:
            embs = [_perturb(v) for v in embs]

        if self.fail_mode == "short_data":
            embs = embs[:1]

        data_items = []
        for i, e in enumerate(embs):
            if self.base64:
                enc = base64.b64encode(e.tobytes()).decode()
                data_items.append({"index": i, "embedding": enc, "object": "embedding"})
            else:
                data_items.append({"index": i, "embedding": e.tolist(), "object": "embedding"})

        resp = {
            "object": "list",
            "data": data_items,
            "model": body.get("model", "test-model"),
            "usage": {
                "prompt_tokens": max(sum(len(s.encode()) for s in inputs), 1),
                "total_tokens": max(sum(len(s.encode()) for s in inputs), 1),
            },
        }

        if self.fail_mode == "missing_usage":
            del resp["usage"]
        elif self.fail_mode == "bad_object":
            resp["object"] = "embedding"

        raw = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


def _serve(handler_cls, timeout=5.0):
    """Start a server on a free port, return (server, port)."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler_cls,
                                          bind_and_activate=False)
    srv.allow_reuse_address = True
    srv.socket = sock
    srv.server_activate()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    return srv, port


def _run(ref_url, arm_url, extra=None, timeout=300):
    """Run embed_cosine.py against two URLs; return (exit_code, stdout, stderr)."""
    cmd = [sys.executable, str(TOOL), ref_url, arm_url, "ref-model", "arm-model"]
    if extra:
        cmd.extend(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


# --------------------------------------------------------------- test cases
def test_identical_vectors_pass():
    """Identical vectors: mean cosine 1.0, PASS at --min 0.999, exit 0."""
    _EmbedServer.perturb = False
    _EmbedServer.fail_mode = None
    _EmbedServer.base64 = False

    srv_ref, port_ref = _serve(_EmbedServer)
    srv_arm, port_arm = _serve(_EmbedServer)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}",
                            ["--min", "0.999"])
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc == 0, f"exit {rc}, stderr: {err}"
    assert "PASS" in out, out
    assert "mean=" in out, out
    import re
    m = re.search(r"mean=([0-9.]+)", out)
    assert m, f"cannot parse mean from {out!r}"
    mean_val = float(m.group(1))
    assert abs(mean_val - 1.0) < 1e-5, f"mean {mean_val} not ~1.0"
    print(f"  identical: mean={mean_val:.8f} exit={rc} — ok")


def test_perturbed_vectors_fail():
    """Perturbed vectors (cos ~0.98): below --min 0.999, exit non-zero."""
    _EmbedServer.perturb = False
    _EmbedServer.fail_mode = None
    _EmbedServer.base64 = False

    class _PerturbedServer(_EmbedServer):
        perturb = True
        fail_mode = None
        base64 = False

    srv_ref, port_ref = _serve(_EmbedServer)
    srv_arm, port_arm = _serve(_PerturbedServer)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}",
                            ["--min", "0.999"])
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc != 0, f"expected non-zero exit, got {rc}; stdout: {out!r}"
    assert "FAIL" in out, out
    import re
    m = re.search(r"min=([0-9.]+)", out)
    assert m, f"cannot parse min from {out!r}"
    min_val = float(m.group(1))
    assert min_val < 0.999, f"min cosine {min_val} should be below 0.999"
    print(f"  perturbed: min={min_val:.6f} exit={rc} — ok")


def test_short_data_fails():
    """Short data: exit non-zero, message mentions length."""
    _EmbedServer.perturb = False
    _EmbedServer.fail_mode = None
    _EmbedServer.base64 = False

    class _ShortServer(_EmbedServer):
        perturb = False
        fail_mode = "short_data"
        base64 = False

    srv_ref, port_ref = _serve(_EmbedServer)
    srv_arm, port_arm = _serve(_ShortServer)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}")
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc != 0, f"expected non-zero exit, got {rc}; stdout: {out!r}  stderr: {err!r}"
    # SystemExit messages go to stderr
    assert "length" in err.lower() or "ERROR" in err, \
        f"expected length error; stdout: {out!r}  stderr: {err!r}"
    print(f"  short data: exit={rc} — ok")


def test_missing_usage_fails():
    """Missing usage: exit non-zero."""
    _EmbedServer.perturb = False
    _EmbedServer.fail_mode = None
    _EmbedServer.base64 = False

    class _NoUsageServer(_EmbedServer):
        perturb = False
        fail_mode = "missing_usage"
        base64 = False

    srv_ref, port_ref = _serve(_EmbedServer)
    srv_arm, port_arm = _serve(_NoUsageServer)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}")
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc != 0, f"expected non-zero exit, got {rc}; stdout: {out!r}  stderr: {err!r}"
    assert "usage" in err.lower() or "ERROR" in err, \
        f"expected usage error; stdout: {out!r}  stderr: {err!r}"
    print(f"  missing usage: exit={rc} — ok")


def test_base64_roundtrip():
    """Base64-encoded embeddings decode to the same floats -> PASS."""
    class _Base64Server(_EmbedServer):
        perturb = False
        fail_mode = None
        base64 = True

    srv_ref, port_ref = _serve(_Base64Server)
    srv_arm, port_arm = _serve(_Base64Server)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}",
                            ["--encoding-format", "base64", "--min", "0.999"])
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc == 0, f"exit {rc}, stderr: {err}"
    assert "PASS" in out, out
    import re
    m = re.search(r"mean=([0-9.]+)", out)
    assert m, f"cannot parse mean from {out!r}"
    mean_val = float(m.group(1))
    assert abs(mean_val - 1.0) < 1e-5, f"mean {mean_val} not ~1.0 in base64 mode"
    print(f"  base64 roundtrip: mean={mean_val:.8f} exit={rc} — ok")


def test_bad_object_fails():
    """Wrong object field: exit non-zero."""
    _EmbedServer.perturb = False
    _EmbedServer.fail_mode = None
    _EmbedServer.base64 = False

    class _BadObjServer(_EmbedServer):
        perturb = False
        fail_mode = "bad_object"
        base64 = False

    srv_ref, port_ref = _serve(_EmbedServer)
    srv_arm, port_arm = _serve(_BadObjServer)
    try:
        rc, out, err = _run(f"http://127.0.0.1:{port_ref}",
                            f"http://127.0.0.1:{port_arm}")
    finally:
        srv_ref.shutdown()
        srv_arm.shutdown()

    assert rc != 0, f"expected non-zero exit, got {rc}; stdout: {out!r}  stderr: {err!r}"
    assert "object" in err.lower() or "ERROR" in err, \
        f"expected object error; stdout: {out!r}  stderr: {err!r}"
    print(f"  bad object: exit={rc} — ok")


if __name__ == "__main__":
    tests = [
        ("identical vectors PASS", test_identical_vectors_pass),
        ("perturbed vectors FAIL", test_perturbed_vectors_fail),
        ("short data FAIL", test_short_data_fails),
        ("missing usage FAIL", test_missing_usage_fails),
        ("base64 roundtrip PASS", test_base64_roundtrip),
        ("bad object FAIL", test_bad_object_fails),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAIL: {name}: {e}")
            failed += 1
        else:
            print(f"PASS: {name}")
    sys.exit(1 if failed else 0)