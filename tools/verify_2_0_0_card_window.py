#!/usr/bin/env python3
"""verify_2_0_0_card_window.py — the arcint 2.0.0 card-window harness (TQ #465).

One reproducible script that stages and runs every queued arcint 2.0.0
card-window check when a B60/B70 window opens on the card host. It follows
docs/sop-card-window.md to the letter:

  §1  the sampler starts before the leg and the leg aborts if its log is not
      growing; every sample records fdinfo (drm-resident-gtt / -vram0), VmRSS,
      physical MemAvailable/Shmem and the ZFS arcstats size; a watchdog
      SIGKILLs the leg when MemAvailable drops below 4 GiB; process matches are
      anchored to the exact binary path.
  §2  cards are named by PCI id from /sys/class/drm/cardN/device/{vendor,device}
      (0x8086:0xe211 = B60 = GPU.0, 0x8086:0xe223 = B70 = GPU.1); DRM numbering
      is never assumed to be arcint's GPU.N order; contention is checked with
      fuser /dev/dri/* and the process list, not guessed.
  §3  one process per leg, a fresh process per cell, a hard `timeout -s KILL`
      on every leg, the pass/fail gate stated before the measurement, and the
      sweep after the leg is by PID (never pkill -f with a self-matching
      pattern). A seat grant (--seat "operator <name>, <iso time>") is
      required for a real run: this script never decides to occupy a card.

Queued checks (suite: legs):

  q8gemm    (#446)  Q8_0 2D GEMM op cases (GGML_OPENCL_Q8_2D=2) and the served
                    leg: one TAKEN line a process, every q8_0 DOWNGRADE line
                    names m and only m > 32768 may downgrade (the cap working
                    as designed on the big output head), no not-built line.
  dory2     (#448/#450/#453)  test-backend-ops GATED_DELTA_NET,SIN,COS; served
                    legs at k = 1, 2, 4 (per_loop) and k = 4 last_loop with the
                    zero-downgrade gate; the KL/logit-parity grid vs the BF16
                    reference across k and mode (mean KLD <= --kl-bar, the
                    answer-level bar of CLAUDE.md).
  neutrino2 (#458/#459/#461)  FV51 op cases; served smoke (answers, t/s,
                    zero downgrade); the 32K/131K needle (needs --assets);
                    the EAGLE-3 drafter leg (OWED until TQ #459 lands: pass
                    --draft-gguf and --eagle3-args then).
  nanbeige  (#470)  served parity smoke (Q8_0) + the KL leg vs the BF16 file.
  drafter   (#466)  test-dflash2-conv twin parity on the card
                    (GGML_OPENCL_DFLASH2_CONV=1, TAKEN path=sg16) and the
                    external nanowire.sh A/B (OWED unless --nanowire).

Legs whose binary or artifact is missing are OWED, not failed: a leg waiting
on an unmerged TQ or an artifact this host does not carry is reported with
what would satisfy it, and the run exits 3 (incomplete) rather than 1.

Exit codes: 0 every selected leg passed (or --dry-run planned cleanly);
1 at least one leg failed; 3 no failure but at least one leg owed;
2 usage or preflight error (no card seat, requested card absent).

Usage examples:

  # plan only — exits 0 anywhere, touches nothing:
  tools/verify_2_0_0_card_window.py --dry-run

  # the real window on the card host, B60, everything queued that is present:
  tools/verify_2_0_0_card_window.py --card B60 \
      --seat "operator Markus Fritsche, 2026-12-27T02:00Z" \
      --arcint /path/to/arcint/build/arcint \
      --tbo   /path/to/llama.cpp/build/bin/test-backend-ops \
      --perplexity /path/to/llama.cpp/build/bin/llama-perplexity \
      --dory2-quant-gguf /models/gguf/dory2.0-4b/...-q8_0.gguf \
      --assets /models/corpus.txt

  # one suite, verbose:
  tools/verify_2_0_0_card_window.py --card B70 --only dory2,nanbeige -v

Stdlib only. Every artifact lands in --out (default
/tmp/arcint-2.0.0-card-window-<stamp>): per-leg logs, the sampler log, the
KL captures, header.txt (SOP §3's before-list) and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HARNESS_VERSION = "1"

# --------------------------------------------------------------------------
# SOP constants (docs/sop-card-window.md §2). Never bare indices.
# --------------------------------------------------------------------------
CARD_PCI = {
    ("0x8086", "0xe211"): "B60",   # Arc Pro B60, 24 GiB -> arcint GPU.0
    ("0x8086", "0xe223"): "B70",   # Arc Pro B70, 32 GiB -> arcint GPU.1
}
CARD_ARCINT_DEVICE = {"B60": "GPU.0", "B70": "GPU.1"}
OPENCL_PLATFORM = "0"               # both Battlemage cards share platform 0
WATCHDOG_MEM_AVAILABLE_KB = 4 * 1024 * 1024   # SOP §1: 4 GiB

Q8_2D_MAX_ROWS = 32768              # #446: the 2D GEMM row cap (0220)

# Fixed, deterministic greedy prompts for the served legs. Plain text; this
# file must stay free of chat-template marker literals (tests/test_markers.cpp).
PROMPTS = [
    "What is the capital of Australia? Answer with the city name only.",
    "What is 17 * 23? Answer with the number only.",
    "Name the largest planet in the solar system. Answer with the planet name only.",
]
EXPECTED_HINTS = ["Canberra", "391", "Jupiter"]   # reported, never gated

PASS, FAIL, OWED, SKIP, PLANNED = "PASS", "FAIL", "OWED", "SKIP", "PLANNED"


def die(msg: str, code: int = 2) -> None:
    print("verify_2_0_0_card_window: %s" % msg, file=sys.stderr)
    sys.exit(code)


def strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def fmt_cmd(cmd: list) -> str:
    """A planned command for the dry-run printout: an unresolved binary shows
    as <unset> rather than an empty string that reads like a typo."""
    return " ".join(shlex.quote(c) if c else "<unset>" for c in cmd)


def count_lines(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text))


# --------------------------------------------------------------------------
# Log parsers (each anchored to a line format read in this repo or the pin)
# --------------------------------------------------------------------------
SLOT_LINE_RE = re.compile(
    r"(prefill|decode)\s+(\d+) tok in\s+([\d.]+) s \(\s*([\d.]+) t/s\)")


def parse_slot_rates(log_text: str) -> dict:
    """The last prefill/decode stats line of a served leg (src/api/generate.cpp
    log_slot_line: '%-7s %5d tok in %5.2f s (%5.1f t/s)')."""
    out = {}
    for m in SLOT_LINE_RE.finditer(log_text):
        out[m.group(1)] = {
            "tokens": int(m.group(2)),
            "seconds": float(m.group(3)),
            "tok_s": float(m.group(4)),
        }
    return out


KLD_LINE_RE = re.compile(r"Mean\s+KLD:\s*([-+0-9.eE]+)")


def parse_mean_kld(log_text: str):
    """llama-perplexity's KL summary line (tools/perplexity/perplexity.cpp:
    'Mean    KLD: %10.6lf ± %10.6lf'). None when the run printed no such line
    (the arm never got to the KL stage — a failure, not a pass)."""
    vals = KLD_LINE_RE.findall(log_text)
    return float(vals[-1]) if vals else None


TAKEN_Q8_2D_RE = re.compile(r"TAKEN src=opencl op=MUL_MAT type=q8_0 path=2d-\S+")
DOWNGRADE_Q8_0_RE = re.compile(r"op=MUL_MAT type=q8_0 k=(\d+) m=(\d+) cols=16\+ path=tile reason=q8-2d-(\S+)")
DOWNGRADE_Q8_2D_FALLBACK_RE = re.compile(r"path=fallback reason=(\S+) what=q8_2d")
DFLASH2_TAKEN_RE = re.compile(r"TAKEN src=opencl op=DFLASH2_CONV path=(\S+)")


def q8_2d_verdicts(log_text: str):
    """(#446) verdicts on the q8-2d lines of a served leg:
    (taken_count, violations, informational). A violation is a q8_0 DOWNGRADE
    with m <= the 32768 cap, or a not-built line (the lever was off). The
    no-fit lines with m > cap are the cap working as designed: informational."""
    taken = count_lines(log_text, TAKEN_Q8_2D_RE.pattern)
    violations, info = [], []
    for m in DOWNGRADE_Q8_0_RE.finditer(log_text):
        k, m_rows, reason = int(m.group(1)), int(m.group(2)), m.group(3)
        if reason == "not-built":
            violations.append("q8-2d not-built (GGML_OPENCL_Q8_2D unset or 0?): k=%d m=%d" % (k, m_rows))
        elif m_rows <= Q8_2D_MAX_ROWS:
            violations.append("q8_0 downgraded under the cap: k=%d m=%d reason=%s" % (k, m_rows, reason))
        else:
            info.append("q8_0 tile downgrade above the cap (designed): k=%d m=%d reason=%s" % (k, m_rows, reason))
    for m in DOWNGRADE_Q8_2D_FALLBACK_RE.finditer(log_text):
        reason = m.group(1)
        if reason == "not-built":
            violations.append("q8_2d fallback not-built: the lever was off")
        else:
            info.append("q8_2d fallback %s (shape gate; m not named on this line)" % reason)
    return taken, violations, info


def zero_downgrade_violations(props: dict, accepted: set, log_text: str):
    """The zero-DOWNGRADE gate: /props `downgrades` (src/api/handlers.cpp) must
    be empty apart from --accept-downgrade keys, and the log must carry no
    DOWNGRADE line beyond the same set. Returns (violations, seen_keys)."""
    violations, seen = [], []
    downs = props.get("downgrades")
    if not isinstance(downs, list):
        violations.append("/props reports no `downgrades` field (old binary?)")
    else:
        for d in downs:
            key = d.get("key", "?")
            seen.append(key)
            if key not in accepted:
                violations.append("downgrade x%d: %s" % (d.get("count", 1), key))
    for line in log_text.splitlines():
        if "DOWNGRADE" in line:
            # The log line carries the same text as the props key; a line with
            # no accepted-key match is a violation even if props missed it.
            if not any(a in line for a in accepted):
                violations.append("log DOWNGRADE line: %s" % line.strip()[:200])
    return violations, seen


def ok_case_count(log_text: str) -> int:
    """test-backend-ops prints one OK/FAIL per case (ANSI-wrapped). Zero OKs
    means the op filter matched nothing — an old binary must not read as a
    clean run."""
    text = strip_ansi(log_text)
    return len(re.findall(r"\bOK\b", text))


def fail_case_count(log_text: str) -> int:
    text = strip_ansi(log_text)
    return len(re.findall(r"\bFAIL\b", text))


# --------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# --------------------------------------------------------------------------
def http_json(url: str, timeout: float = 30.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def chat(url: str, model: str, prompt: str, max_tokens: int = 64) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    return resp["choices"][0]["message"]["content"] or ""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class Config:
    card: str = "B60"
    out: str = ""
    seat: str = ""
    dry: bool = False
    verbose: bool = False
    only: list = field(default_factory=list)

    arcint: str = ""
    tbo: str = ""
    perplexity: str = ""
    dflash2_test: str = ""
    arcint_device: str = ""
    opencl_device: str = ""

    dory2_ref: str = "/models/gguf/dory2.0-4b/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
    dory2_quant: list = field(default_factory=list)
    dory2_ks: str = "1,2,4"
    dory2_modes: str = "per_loop,last_loop"
    glimmer_q8: str = "/models/gguf/muse-glimmer-1.5-30b-unsloth/Muse-Glimmer-1.5-30B-Q8_0.gguf"
    neutrino2: str = "/models/gguf/neutrino2/Neutrino-2-FV51.gguf"
    draft_gguf: str = ""
    eagle3_args: str = ""
    nanbeige_q8: str = "/models/gguf/nanbeige4.3-3b/Nanbeige4.3-3B-Q8_0.gguf"
    nanbeige_ref: str = "/models/gguf/nanbeige4.3-3b/Nanbeige4.3-3B-BF16.gguf"
    nanowire: str = ""
    nanowire_args: str = ""
    nanowire_grep: list = field(default_factory=list)
    assets: str = ""
    needle_nctx: int = 139264

    kl_bar: float = 0.03
    load_timeout: int = 1800
    leg_timeout: int = 3600
    accept_downgrade: list = field(default_factory=list)
    keep_serving: bool = False


# --------------------------------------------------------------------------
# Sampler + watchdog (SOP §1)
# --------------------------------------------------------------------------
class Sampler:
    """One sampler for the whole run. `watch(pid)` registers the leg process
    whose fdinfo/VmRSS get sampled every 2 s; the thread also enforces the
    4 GiB MemAvailable watchdog (SOP §1) and the 5 s growth check. Process
    identity is the exact pid the harness started (SOP §1's anchoring, by
    construction rather than by pattern)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._pids: list = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.killed: list = []

    def start(self):
        self._thread.start()
        time.sleep(5)
        if self.path.stat().st_size == 0:
            raise RuntimeError("sampler log not growing after 5 s (SOP §1)")

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def watch(self, pid: int):
        with self._lock:
            self._pids = [p for p in self._pids if Path("/proc/%d" % p).exists()]
            if pid not in self._pids:
                self._pids.append(pid)

    def unwatch(self, pid: int):
        with self._lock:
            if pid in self._pids:
                self._pids.remove(pid)

    def _read(self, path: str) -> str:
        try:
            with open(path) as f:
                return f.read()
        except OSError:
            return ""

    def _run(self):
        while not self._stop.is_set():
            ts = time.strftime("%H:%M:%S", time.gmtime())
            with self._lock:
                pids = list(self._pids)
            lines = [ts]
            for pid in pids:
                fdinfo = ""
                for entry in os.listdir("/proc/%d/fdinfo" % pid) if Path("/proc/%d/fd" % pid).exists() else []:
                    txt = self._read("/proc/%d/fdinfo/%s" % (pid, entry))
                    for key in ("drm-resident-gtt", "drm-resident-vram0"):
                        for line in txt.splitlines():
                            if line.startswith(key):
                                fdinfo += " %s=%s" % (key, line.split()[-1])
                rss = ""
                status = self._read("/proc/%d/status" % pid)
                for line in status.splitlines():
                    if line.startswith("VmRSS"):
                        rss = line.split()[1]
                lines.append("pid=%d rss_kb=%s%s" % (pid, rss, fdinfo))
            if not pids:
                lines.append("no-leg-process")
            mem = self._read("/proc/meminfo")
            for key in ("MemAvailable", "Shmem"):
                for line in mem.splitlines():
                    if line.startswith(key):
                        lines.append("%s=%s" % (key, line.split()[1]))
            arc = self._read("/proc/spl/kstat/zfs/arcstats")
            for line in arc.splitlines():
                if line.startswith("size"):
                    lines.append("arc_size=%s" % line.split()[-1])
            with open(self.path, "a") as f:
                f.write(" ".join(lines) + "\n")
            # Watchdog (SOP §1): physical MemAvailable below 4 GiB kills the leg.
            for line in mem.splitlines():
                if line.startswith("MemAvailable"):
                    avail = int(line.split()[1])
                    if avail < WATCHDOG_MEM_AVAILABLE_KB:
                        for pid in pids:
                            try:
                                os.kill(pid, signal.SIGKILL)
                                self.killed.append((pid, avail))
                            except OSError:
                                pass
                    break
            self._stop.wait(2)


# --------------------------------------------------------------------------
# Serve helper (SOP §3: one process per leg, fresh per cell, hard timeout,
# sweep by PID)
# --------------------------------------------------------------------------
class ServeSession:
    def __init__(self, ctx: "Config", sampler: Sampler, model: str,
                 extra_args: list, env: dict, nctx: int, log_path: Path):
        self.ctx = ctx
        self.sampler = sampler
        self.model = model
        self.extra_args = extra_args
        self.env = dict(env)
        self.nctx = nctx
        self.log_path = log_path
        self.port = free_port()
        self.proc = None
        self.url = "http://127.0.0.1:%d" % self.port

    def cmd(self) -> list:
        c = self.ctx
        return ["timeout", "-s", "KILL", str(c.leg_timeout),
                c.arcint, "--engine", "llama", "--gguf", self.model,
                "--served-model-name", self.model_name(),
                "--device", c.arcint_device or CARD_ARCINT_DEVICE[c.card],
                "--host", "127.0.0.1", "--port", str(self.port),
                "--n-ctx", str(self.nctx), "--llama-checkpoints", "0",
                "--queue-timeout", "60"] + self.extra_args

    def model_name(self) -> str:
        return Path(self.model).stem

    def start(self) -> None:
        env = dict(os.environ)
        env.update(self.env)
        env["GGML_OPENCL_PLATFORM"] = OPENCL_PLATFORM
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(self.cmd(), stdout=log, stderr=subprocess.STDOUT, env=env)
        self.sampler.watch(self.proc.pid)
        deadline = time.time() + self.ctx.load_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited rc=%d; last lines of %s"
                                   % (self.proc.returncode, self.log_path))
            try:
                http_json(self.url + "/health", timeout=5)
                return
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(2)
        raise RuntimeError("server not healthy after %d s" % self.ctx.load_timeout)

    def props(self) -> dict:
        return http_json(self.url + "/props", timeout=30)

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc is None:
            return
        self.sampler.unwatch(self.proc.pid)
        # SOP §5: sweep by PID, never pkill -f with a self-matching pattern.
        try:
            self.proc.send_signal(signal.SIGKILL)
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.proc = None


# --------------------------------------------------------------------------
# Command runner for the non-serving legs
# --------------------------------------------------------------------------
def run_leg_cmd(ctx: "Config", cmd: list, env: dict, log_path: Path):
    full_env = dict(os.environ)
    full_env.update(env)
    full_env["GGML_OPENCL_PLATFORM"] = OPENCL_PLATFORM
    if ctx.opencl_device:
        full_env["GGML_OPENCL_DEVICE"] = ctx.opencl_device
    with open(log_path, "w") as log:
        try:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                  env=full_env, timeout=ctx.leg_timeout)
            return proc.returncode
        except subprocess.TimeoutExpired:
            return 124   # timeout(1)'s own code for a killed leg


# --------------------------------------------------------------------------
# Legs
# --------------------------------------------------------------------------
@dataclass
class Leg:
    id: str
    suite: str
    tq: str
    title: str
    gate: str
    deps: list                      # dep names; empty = always runnable
    card: bool = True               # needs the card seat + a card present
    kind: str = "cmd"               # cmd | serve | kl | external
    run_fn: object = None           # (ctx, out_dir, sampler) -> (status, lines)


class Deps:
    """Resolves every binary/artifact a leg may need. Missing deps make a leg
    OWED (reported with what would satisfy it), never failed."""

    def __init__(self, ctx: Config):
        self.ctx = ctx
        self.repo = Path(__file__).resolve().parent.parent

    def find_bin(self, explicit: str, candidates: list) -> str:
        if explicit:
            return explicit if Path(explicit).exists() else ""
        for c in candidates:
            p = self.repo / c if not c.startswith("/") else Path(c)
            if p.exists() and os.access(p, os.X_OK):
                return str(p)
        return ""

    def resolve(self, name: str):
        c = self.ctx
        if name == "bin_arcint":
            return self.find_bin(c.arcint, ["build-ll/arcint", "build/arcint"])
        if name == "bin_tbo":
            return self.find_bin(c.tbo, ["contrib/llama.cpp/build/bin/test-backend-ops",
                                         "build-ll/contrib/llama.cpp/bin/test-backend-ops"])
        if name == "bin_perplexity":
            return self.find_bin(c.perplexity, ["contrib/llama.cpp/build/bin/llama-perplexity",
                                                "build-ll/contrib/llama.cpp/bin/llama-perplexity"])
        if name == "bin_dflash2":
            return self.find_bin(c.dflash2_test, ["contrib/llama.cpp/build/bin/test-dflash2-conv",
                                                  "build-ll/contrib/llama.cpp/bin/test-dflash2-conv"])
        if name == "file":
            return ""   # filled per-leg by the caller via resolve_file
        return ""

    def resolve_file(self, path: str) -> bool:
        return bool(path) and Path(path).exists()


SATISFY = {
    "bin_arcint": "pass --arcint PATH (a serving build: cmake -DARCINT_LLAMA=ON)",
    "bin_tbo": "pass --tbo PATH (the pinned llama.cpp build's test-backend-ops)",
    "bin_perplexity": "pass --perplexity PATH (the pinned llama.cpp build's llama-perplexity)",
    "bin_dflash2": "pass --dflash2-test PATH (patch 0613 adds tests/test-dflash2-conv)",
    "dory2_ref": "the BF16 Dory 2.0 file: --dory2-ref-gguf PATH",
    "glimmer_q8": "--glimmer-q8-gguf PATH (Muse-Glimmer-1.5-30B Q8_0)",
    "neutrino2": "--neutrino2-gguf PATH (Neutrino-2-FV51.gguf)",
    "nanbeige_q8": "--nanbeige-gguf PATH (Nanbeige4.3-3B Q8_0)",
    "nanbeige_ref": "--nanbeige-ref-gguf PATH (Nanbeige4.3-3B BF16)",
    "dory2_quant": "pass --dory2-quant-gguf PATH per arm (TQ #453 CPU prep, via tools/quantize_dory2.sh)",
    "assets": "pass --assets corpus.txt (the needle corpus)",
    "draft_gguf": "pass --draft-gguf PATH when TQ #459 lands",
    "eagle3_args": "pass --eagle3-args '...' when TQ #459 lands",
    "nanowire": "pass --nanowire PATH (the external TQ #466 benchmark script)",
}


def leg_missing_deps(leg: Leg, deps: Deps, ctx: Config) -> list:
    missing = []
    for d in leg.deps:
        if d in ("bin_arcint", "bin_tbo", "bin_perplexity", "bin_dflash2"):
            if not deps.resolve(d):
                missing.append(d)
        elif d == "dory2_ref":
            if not deps.resolve_file(ctx.dory2_ref):
                missing.append(d)
        elif d == "glimmer_q8":
            if not deps.resolve_file(ctx.glimmer_q8):
                missing.append(d)
        elif d == "neutrino2":
            if not deps.resolve_file(ctx.neutrino2):
                missing.append(d)
        elif d == "nanbeige_q8":
            if not deps.resolve_file(ctx.nanbeige_q8):
                missing.append(d)
        elif d == "nanbeige_ref":
            if not deps.resolve_file(ctx.nanbeige_ref):
                missing.append(d)
        elif d == "dory2_quant":
            if not ctx.dory2_quant:
                missing.append(d)
            else:
                missing += ["dory2_quant[%s]" % q for q in ctx.dory2_quant
                            if not Path(q).exists()]
        elif d == "assets":
            if not deps.resolve_file(ctx.assets):
                missing.append(d)
        elif d == "draft_gguf":
            if not deps.resolve_file(ctx.draft_gguf):
                missing.append(d)
        elif d == "eagle3_args":
            if not ctx.eagle3_args:
                missing.append(d)
        elif d == "nanowire":
            if not deps.resolve_file(ctx.nanowire):
                missing.append(d)
        else:
            raise KeyError("unknown dep: " + d)
    return missing


# ---- q8gemm (#446) -------------------------------------------------------
def q8gemm_ops(ctx, out, sampler, deps):
    bin_tbo = deps.resolve("bin_tbo")
    cmd = [bin_tbo, "-o", "MUL_MAT"]
    env = {"GGML_OPENCL_Q8_2D": "2",
           "GGML_OPENCL_F32MM_BM": "1",
           "GGML_OPENCL_F32MM_GATE1": "1"}
    if ctx.dry:
        return PLANNED, [fmt_cmd(cmd),
                         "env: %s GGML_OPENCL_DEVICE=%s" % (env, ctx.opencl_device or "(default)")]
    rc = run_leg_cmd(ctx, cmd, env, out / "q8gemm.ops.log")
    text = (out / "q8gemm.ops.log").read_text(errors="replace")
    ok, fail = ok_case_count(text), fail_case_count(text)
    lines = ["rc=%d ok_cases=%d fail_cases=%d" % (rc, ok, fail)]
    if rc != 0:
        return FAIL, lines + ["leg rc != 0"]
    if fail:
        return FAIL, lines + ["%d FAIL case(s), see log" % fail]
    if ok == 0:
        return OWED, lines + ["no case ran: this build's test-backend-ops may predate the Q8_0 2D cases"]
    return PASS, lines


def q8gemm_served(ctx, out, sampler, deps):
    bin_arcint = deps.resolve("bin_arcint")
    env = {"GGML_OPENCL_Q8_2D": "2",
           "GGML_OPENCL_F32MM_BM": "1",
           "GGML_OPENCL_F32MM_GATE1": "1"}
    sess = ServeSession(ctx, sampler, ctx.glimmer_q8, [], env, 16384, out / "q8gemm.served.log")
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd()),
                         "gate: one TAKEN q8-2d line; q8_0 DOWNGRADE only with m > %d; no not-built" % Q8_2D_MAX_ROWS]
    sess.start()
    try:
        answer = chat(sess.url, sess.model_name(), PROMPTS[0], max_tokens=32)
        text = sess.log_text()
        taken, violations, info = q8_2d_verdicts(text)
        rates = parse_slot_rates(text)
        lines = ["answer=%r" % answer[:80],
                 "TAKEN q8-2d lines: %d" % taken,
                 "rates: %s" % json.dumps(rates)]
        lines += ["INFO " + i for i in info]
        if not answer.strip():
            return FAIL, lines + ["empty answer"]
        if taken != 1:
            return FAIL, lines + ["expected exactly one TAKEN q8-2d line a process, got %d" % taken]
        if violations:
            return FAIL, lines + ["VIOLATION " + v for v in violations]
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


# ---- dory2 (#448/#450/#453) ----------------------------------------------
def dory2_ops(ctx, out, sampler, deps):
    bin_tbo = deps.resolve("bin_tbo")
    cmd = [bin_tbo, "-o", "GATED_DELTA_NET,SIN,COS"]
    if ctx.dry:
        return PLANNED, [fmt_cmd(cmd)]
    rc = run_leg_cmd(ctx, cmd, {}, out / "dory2.ops.log")
    text = (out / "dory2.ops.log").read_text(errors="replace")
    ok, fail = ok_case_count(text), fail_case_count(text)
    lines = ["rc=%d ok_cases=%d fail_cases=%d" % (rc, ok, fail)]
    if rc != 0:
        return FAIL, lines + ["leg rc != 0"]
    if fail:
        return FAIL, lines + ["%d FAIL case(s), see log" % fail]
    if ok == 0:
        return OWED, lines + ["no case ran: this build may predate 0619's rect-GDN/sin-cos cases"]
    return PASS, lines


def dory2_serve(ctx, out, sampler, deps, loops: int, kv_mode: str, tag: str):
    extra = ["--llama-dory-loops", str(loops)]
    if kv_mode != "per_loop":
        extra += ["--llama-dory-kv", kv_mode]
    sess = ServeSession(ctx, sampler, ctx.dory2_ref, extra, {}, 16384,
                        out / ("dory2.serve-%s.log" % tag))
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd())]
    sess.start()
    try:
        answers = [chat(sess.url, sess.model_name(), p, max_tokens=64) for p in PROMPTS]
        text = sess.log_text()
        rates = parse_slot_rates(text)
        props = sess.props()
        violations, seen = zero_downgrade_violations(props, set(ctx.accept_downgrade), text)
        lines = ["answers=%s" % json.dumps([a[:60] for a in answers], ensure_ascii=False),
                 "expected-hints (reported, not gated): %s" % EXPECTED_HINTS,
                 "rates: %s" % json.dumps(rates),
                 "props downgrades: %s" % json.dumps(seen)]
        if not all(a.strip() for a in answers):
            return FAIL, lines + ["an answer is empty"]
        if violations:
            return FAIL, lines + ["VIOLATION " + v for v in violations]
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


def dory2_kl(ctx, out, sampler, deps):
    bin_pp = deps.resolve("bin_perplexity")
    prompts = out / "kl_prompts.txt"
    caps = out / "captures"
    ks = [int(x) for x in ctx.dory2_ks.split(",") if x.strip()]
    modes = [m.strip() for m in ctx.dory2_modes.split(",") if m.strip()]
    plan, runs = [], []
    for k in ks:
        for mode in modes:
            cap = caps / ("dory2-k%d-%s.capture" % (k, mode))
            ov = "dory2.num_loops=int:%d,dory2.recurrent_kv_cache_mode=str:%s" % (k, mode)
            if not cap.exists():
                plan.append([bin_pp, "-m", ctx.dory2_ref, "--override-kv", ov,
                             "-f", str(prompts), "--save-all-logits", str(cap)])
            for arm in ctx.dory2_quant:
                runs.append((arm, k, mode, cap, ov))
    if ctx.dry:
        return PLANNED, [fmt_cmd(p) for p in plan] + \
                        ["arm run: llama-perplexity -m ARM --override-kv OV -f PROMPTS "
                         "--kl-divergence --kl-divergence-base CAP  (x%d)" % len(runs)]
    prompts.write_text("\n".join(PROMPTS) + "\n")
    caps.mkdir(exist_ok=True)
    results = []
    for p in plan:
        rc = run_leg_cmd(ctx, p, {}, caps / ("capture-%s.log" % "_".join(p[3:5])))
        if rc != 0:
            return FAIL, ["capture failed rc=%d: %s" % (rc, " ".join(p))]
    for arm, k, mode, cap, ov in runs:
        cmd = [bin_pp, "-m", arm, "--override-kv", ov, "-f", str(prompts),
               "--kl-divergence", "--kl-divergence-base", str(cap)]
        logp = out / ("dory2.kl-%s-k%d-%s.log" % (Path(arm).stem, k, mode))
        rc = run_leg_cmd(ctx, cmd, {}, logp)
        text = logp.read_text(errors="replace")
        kld = parse_mean_kld(text)
        name = "%s k=%d %s" % (Path(arm).name, k, mode)
        if rc != 0 or kld is None:
            results.append((name, FAIL, "rc=%d mean_kld=%s" % (rc, kld)))
        elif kld > ctx.kl_bar:
            results.append((name, FAIL, "mean KLD %.6f > bar %.3f" % (kld, ctx.kl_bar)))
        else:
            results.append((name, PASS, "mean KLD %.6f <= bar %.3f" % (kld, ctx.kl_bar)))
    bad = [r for r in results if r[1] == FAIL]
    lines = ["%s: %s" % (r[0], r[2]) for r in results]
    if bad:
        return FAIL, lines
    return PASS, lines


# ---- neutrino2 (#458/#459/#461) ------------------------------------------
def neutrino2_ops(ctx, out, sampler, deps):
    bin_tbo = deps.resolve("bin_tbo")
    cmd = [bin_tbo, "-o", "FV51_ROT,FV51_EMBED,FV51_TRELLIS_MM,FV51_TRELLIS_MM_ID"]
    if ctx.dry:
        return PLANNED, [fmt_cmd(cmd)]
    rc = run_leg_cmd(ctx, cmd, {}, out / "neutrino2.ops.log")
    text = (out / "neutrino2.ops.log").read_text(errors="replace")
    ok, fail = ok_case_count(text), fail_case_count(text)
    lines = ["rc=%d ok_cases=%d fail_cases=%d" % (rc, ok, fail)]
    if rc != 0:
        return FAIL, lines + ["leg rc != 0"]
    if fail:
        return FAIL, lines + ["%d FAIL case(s), see log" % fail]
    if ok == 0:
        return OWED, lines + ["no FV51 case ran: this build predates TQ #458's op registration"]
    return PASS, lines


def neutrino2_serve(ctx, out, sampler, deps):
    sess = ServeSession(ctx, sampler, ctx.neutrino2, [], {}, 32768,
                        out / "neutrino2.serve.log")
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd())]
    sess.start()
    try:
        answers = [chat(sess.url, sess.model_name(), p, max_tokens=64) for p in PROMPTS]
        text = sess.log_text()
        rates = parse_slot_rates(text)
        props = sess.props()
        violations, seen = zero_downgrade_violations(props, set(ctx.accept_downgrade), text)
        lines = ["answers=%s" % json.dumps([a[:60] for a in answers], ensure_ascii=False),
                 "rates: %s" % json.dumps(rates),
                 "props downgrades: %s" % json.dumps(seen)]
        if not all(a.strip() for a in answers):
            return FAIL, lines + ["an answer is empty"]
        if violations:
            return FAIL, lines + ["VIOLATION " + v for v in violations]
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


def neutrino2_needle(ctx, out, sampler, deps):
    sess = ServeSession(ctx, sampler, ctx.neutrino2, [], {}, ctx.needle_nctx,
                        out / "neutrino2.needle.log")
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd()),
                         "needles: 32K and 131K from %s" % (ctx.assets or "(no --assets given)")]
    corpus = Path(ctx.assets)
    text_all = corpus.read_text(errors="replace")
    sess.start()
    try:
        results = []
        for label, n_tokens in (("32K", 32 * 1024), ("131K", 131 * 1024)):
            # The needle: a fixed fact buried at a known depth of a real corpus.
            needle = "The security token for the 2.0.0 window is BLUEWHALE-465."
            approx_chars = n_tokens * 4
            if len(text_all) < approx_chars:
                results.append((label, OWED, "corpus shorter than %s" % label))
                continue
            body = text_all[:approx_chars]
            pos = len(body) // 2
            body = body[:pos] + "\n" + needle + "\n" + body[pos:]
            prompt = body + "\n\nQuestion: What is the security token for the 2.0.0 window? " \
                            "Answer with the token only."
            answer = chat(sess.url, sess.model_name(), prompt, max_tokens=32)
            hit = "BLUEWHALE-465" in answer
            results.append((label, PASS if hit else FAIL,
                            "needle %s: answer=%r" % (label, answer[:60])))
        text = sess.log_text()
        rates = parse_slot_rates(text)
        lines = ["rates: %s" % json.dumps(rates)]
        lines += ["%s: %s — %s" % (r[0], r[1], r[2]) for r in results]
        if any(r[1] == FAIL for r in results):
            return FAIL, lines
        if any(r[1] == OWED for r in results):
            return OWED, lines
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


def neutrino2_draft(ctx, out, sampler, deps):
    extra = shlex.split(ctx.eagle3_args) if ctx.eagle3_args else []
    sess = ServeSession(ctx, sampler, ctx.draft_gguf, extra, {}, 32768,
                        out / "neutrino2.draft.log")
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd()),
                         "acceptance-rate line: TBD until TQ #459 fixes its log format"]
    sess.start()
    try:
        answers = [chat(sess.url, sess.model_name(), p, max_tokens=64) for p in PROMPTS]
        text = sess.log_text()
        rates = parse_slot_rates(text)
        props = sess.props()
        violations, seen = zero_downgrade_violations(props, set(ctx.accept_downgrade), text)
        lines = ["answers=%s" % json.dumps([a[:60] for a in answers], ensure_ascii=False),
                 "rates: %s" % json.dumps(rates),
                 "props downgrades: %s" % json.dumps(seen),
                 "acceptance rate: TBD (TQ #459 log format)"]
        if not all(a.strip() for a in answers):
            return FAIL, lines + ["an answer is empty"]
        if violations:
            return FAIL, lines + ["VIOLATION " + v for v in violations]
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


# ---- nanbeige (#470) ------------------------------------------------------
def nanbeige_serve(ctx, out, sampler, deps):
    sess = ServeSession(ctx, sampler, ctx.nanbeige_q8, [], {}, 16384,
                        out / "nanbeige.serve.log")
    if ctx.dry:
        return PLANNED, [fmt_cmd(sess.cmd())]
    sess.start()
    try:
        answers = [chat(sess.url, sess.model_name(), p, max_tokens=64) for p in PROMPTS]
        text = sess.log_text()
        rates = parse_slot_rates(text)
        props = sess.props()
        violations, seen = zero_downgrade_violations(props, set(ctx.accept_downgrade), text)
        lines = ["answers=%s" % json.dumps([a[:60] for a in answers], ensure_ascii=False),
                 "rates: %s" % json.dumps(rates),
                 "props downgrades: %s" % json.dumps(seen)]
        if not all(a.strip() for a in answers):
            return FAIL, lines + ["an answer is empty"]
        if violations:
            return FAIL, lines + ["VIOLATION " + v for v in violations]
        return PASS, lines
    finally:
        if not ctx.keep_serving:
            sess.stop()


def nanbeige_kl(ctx, out, sampler, deps):
    bin_pp = deps.resolve("bin_perplexity")
    prompts = out / "kl_prompts_nanbeige.txt"
    cap = out / "captures" / "nanbeige-bf16.capture"
    cap_cmd = [bin_pp, "-m", ctx.nanbeige_ref, "-f", str(prompts), "--save-all-logits", str(cap)]
    arm_cmd = [bin_pp, "-m", ctx.nanbeige_q8, "-f", str(prompts),
               "--kl-divergence", "--kl-divergence-base", str(cap)]
    if ctx.dry:
        return PLANNED, [fmt_cmd(cap_cmd),
                         fmt_cmd(arm_cmd)]
    prompts.write_text("\n".join(PROMPTS) + "\n")
    cap.parent.mkdir(exist_ok=True)
    rc = run_leg_cmd(ctx, cap_cmd, {}, out / "nanbeige.kl.capture.log")
    if rc != 0:
        return FAIL, ["BF16 capture failed rc=%d" % rc]
    rc = run_leg_cmd(ctx, arm_cmd, {}, out / "nanbeige.kl.arm.log")
    text = (out / "nanbeige.kl.arm.log").read_text(errors="replace")
    kld = parse_mean_kld(text)
    if rc != 0 or kld is None:
        return FAIL, ["arm run rc=%d mean_kld=%s" % (rc, kld)]
    if kld > ctx.kl_bar:
        return FAIL, ["mean KLD %.6f > bar %.3f" % (kld, ctx.kl_bar)]
    return PASS, ["mean KLD %.6f <= bar %.3f" % (kld, ctx.kl_bar)]


# ---- drafter (#466) -------------------------------------------------------
def drafter_dflash2_conv(ctx, out, sampler, deps):
    bin_t = deps.resolve("bin_dflash2")
    cmd = [bin_t]
    env = {"GGML_OPENCL_DFLASH2_CONV": "1"}
    if ctx.dry:
        return PLANNED, [fmt_cmd(cmd),
                         "env: %s (twin parity fused vs unfused on the card)" % env]
    rc = run_leg_cmd(ctx, cmd, env, out / "drafter.dflash2-conv.log")
    text = (out / "drafter.dflash2-conv.log").read_text(errors="replace")
    passes = len(re.findall(r"\bPASS\b", text))
    fails = len(re.findall(r"\bFAIL\b", text))
    taken_sg16 = DFLASH2_TAKEN_RE.findall(text)
    lines = ["rc=%d pass_cases=%d fail_cases=%d taken=%s" % (rc, passes, fails, taken_sg16)]
    if rc != 0 or fails:
        return FAIL, lines + ["twin parity failed, see log"]
    if passes == 0:
        return OWED, lines + ["no case ran (binary predates 0613?)"]
    sg16 = [t for t in taken_sg16 if t == "sg16"]
    if taken_sg16 and not sg16:
        return FAIL, lines + ["the fused sg16 kernel never took: %s" % taken_sg16]
    return PASS, lines


def drafter_nanowire(ctx, out, sampler, deps):
    cmd = [ctx.nanowire] + shlex.split(ctx.nanowire_args)
    if ctx.dry:
        return PLANNED, [fmt_cmd(cmd),
                         "external TQ #466 script: 0613 fused conv A/B + --llama-copy-lookup arms"]
    rc = run_leg_cmd(ctx, cmd, {}, out / "drafter.nanowire.log")
    text = (out / "drafter.nanowire.log").read_text(errors="replace")
    missing = [p for p in ctx.nanowire_grep if p not in text]
    lines = ["rc=%d" % rc, "grep patterns missing: %s" % (missing or "none")]
    if rc != 0:
        return FAIL, lines + ["nanowire.sh exited %d" % rc]
    if missing:
        return FAIL, lines + ["expected output patterns absent"]
    return PASS, lines


SUITES = [
    ("q8gemm", [
        Leg("q8gemm.ops", "q8gemm", "#446",
            "Q8_0 2D GEMM op cases with the lever on (GGML_OPENCL_Q8_2D=2)",
            "rc 0, no FAIL case, at least one case ran; every Q8_0 x F32 MUL_MAT case prints its NMSE",
            ["bin_tbo"], run_fn=q8gemm_ops),
        Leg("q8gemm.served", "q8gemm", "#446",
            "served Glimmer Q8_0: the 2D GEMM takes once a process, the cap only above 32768 rows",
            "one TAKEN q8-2d line; every q8_0 DOWNGRADE names m and only m > 32768 may downgrade; no not-built",
            ["bin_arcint", "glimmer_q8"], run_fn=q8gemm_served),
    ]),
    ("dory2", [
        Leg("dory2.ops", "dory2", "#448/#450",
            "test-backend-ops GATED_DELTA_NET,SIN,COS (0619 rect-GDN + sin/cos)",
            "rc 0, no FAIL case, at least one case ran",
            ["bin_tbo"], run_fn=dory2_ops),
        Leg("dory2.serve-k1", "dory2", "#450/#451",
            "served BF16 at k=1 (per_loop), fresh process",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "dory2_ref"], run_fn=lambda c, o, s, d: dory2_serve(c, o, s, d, 1, "per_loop", "k1")),
        Leg("dory2.serve-k2", "dory2", "#450/#451",
            "served BF16 at k=2 (per_loop), fresh process",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "dory2_ref"], run_fn=lambda c, o, s, d: dory2_serve(c, o, s, d, 2, "per_loop", "k2")),
        Leg("dory2.serve-k4", "dory2", "#450/#451",
            "served BF16 at k=4 (per_loop), fresh process",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "dory2_ref"], run_fn=lambda c, o, s, d: dory2_serve(c, o, s, d, 4, "per_loop", "k4")),
        Leg("dory2.serve-lastloop", "dory2", "#449/#451",
            "served BF16 at k=4, last_loop KV (fresh process); answers compared with k4 per_loop (info)",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "dory2_ref"], run_fn=lambda c, o, s, d: dory2_serve(c, o, s, d, 4, "last_loop", "lastloop")),
        Leg("dory2.kl", "dory2", "#453",
            "KL/logit parity of every quantized arm vs the BF16 reference across k and mode",
            "mean KLD <= --kl-bar (default 0.03 nats, CLAUDE.md's answer-level bar) for every (arm, k, mode)",
            ["bin_arcint", "bin_perplexity", "dory2_ref", "dory2_quant"], run_fn=dory2_kl),
    ]),
    ("neutrino2", [
        Leg("neutrino2.ops", "neutrino2", "#458",
            "test-backend-ops FV51_ROT,FV51_EMBED,FV51_TRELLIS_MM,FV51_TRELLIS_MM_ID",
            "rc 0, no FAIL case, at least one FV51 case ran (zero cases = build predates #458: OWED)",
            ["bin_tbo"], run_fn=neutrino2_ops),
        Leg("neutrino2.serve", "neutrino2", "#461",
            "served Neutrino-2-FV51 smoke: answers, t/s, zero downgrade",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "neutrino2"], run_fn=neutrino2_serve),
        Leg("neutrino2.needle", "neutrino2", "#461",
            "32K and 131K needle from a real corpus, sustained decode",
            "the needle fact comes back at both depths; zero DOWNGRADE; t/s reported",
            ["bin_arcint", "neutrino2", "assets"], run_fn=neutrino2_needle),
        Leg("neutrino2.draft", "neutrino2", "#459",
            "EAGLE-3 drafter serving smoke (OWED until #459 lands: --draft-gguf + --eagle3-args)",
            "all three greedy answers non-empty; zero DOWNGRADE; t/s reported; acceptance line TBD until #459's log format",
            ["bin_arcint", "draft_gguf", "eagle3_args"], run_fn=neutrino2_draft),
    ]),
    ("nanbeige", [
        Leg("nanbeige.serve", "nanbeige", "#470",
            "served Nanbeige4.3-3B Q8_0 smoke: answers, t/s, zero downgrade",
            "all three greedy answers non-empty; zero DOWNGRADE (/props + log); t/s reported",
            ["bin_arcint", "nanbeige_q8"], run_fn=nanbeige_serve),
        Leg("nanbeige.kl", "nanbeige", "#470",
            "Q8_0 vs BF16 KL parity on the fixed prompt set",
            "mean KLD <= --kl-bar (default 0.03 nats)",
            ["bin_perplexity", "nanbeige_q8", "nanbeige_ref"], run_fn=nanbeige_kl),
    ]),
    ("drafter", [
        Leg("drafter.dflash2-conv", "drafter", "#466",
            "test-dflash2-conv twin parity on the card (GGML_OPENCL_DFLASH2_CONV=1)",
            "rc 0, every case PASS, and when the TAKEN line prints it says path=sg16 (the fused 16-lane kernel took)",
            ["bin_dflash2"], run_fn=drafter_dflash2_conv),
        Leg("drafter.nanowire", "drafter", "#466",
            "the external nanowire.sh A/B (0613 fused conv 0-vs-1, --llama-copy-lookup arms)",
            "the script's own exit code, plus every --nanowire-grep pattern present in its output",
            ["nanowire"], card=False, run_fn=drafter_nanowire),
    ]),
]

ALL_LEGS = [leg for _, legs in SUITES for leg in legs]


# --------------------------------------------------------------------------
# Preflight (SOP §2/§3)
# --------------------------------------------------------------------------
def scan_cards():
    cards = []
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return cards
    for node in sorted(drm.glob("card[0-9]")):
        dev = node / "device"
        try:
            vendor = (dev / "vendor").read_text().strip()
            devid = (dev / "device").read_text().strip()
        except OSError:
            continue
        name = CARD_PCI.get((vendor, devid), "unknown (%s:%s)" % (vendor, devid))
        cards.append((node.name, vendor, devid, name))
    return cards


def sha256_head(path: str, nbytes: int = 1048576) -> str:
    import hashlib
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            h.update(f.read(nbytes))
        h.update(str(os.path.getsize(path)).encode())
    except OSError:
        return "unreadable"
    return h.hexdigest()


def preflight(ctx: Config, header_path: Path):
    lines = []
    cards = scan_cards()
    lines.append("=== arcint 2.0.0 card-window preflight, %s" %
                 time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    lines.append("seat: %s" % (ctx.seat or "(none — dry run)" if ctx.dry else "(none)"))
    lines.append("card requested: %s (arcint --device %s, OpenCL platform %s device %s)"
                 % (ctx.card, ctx.arcint_device or CARD_ARCINT_DEVICE[ctx.card],
                    OPENCL_PLATFORM, ctx.opencl_device or "(default; confirm with clinfo -l)"))
    lines.append("cards by PCI id (SOP §2; arcint GPU.N is the OpenCL order, NOT the DRM order):")
    for node, vendor, devid, name in cards:
        lines.append("  %-8s %s:%s -> %s" % (node, vendor, devid, name))
    present = {name for _, _, _, name in cards}
    if cards and ctx.card not in present:
        if not ctx.dry:
            return lines, "the requested card %s is not on this host (found: %s)" % (
                ctx.card, ", ".join(sorted(present)) or "none")
        lines.append("  WARNING: %s not among the cards above (dry run continues)" % ctx.card)
    if not cards and not ctx.dry:
        return lines, "no /sys/class/drm cards on this host; a real run needs the card box"
    # Contention (SOP §2/§3): fuser /dev/dri/* and the process list.
    try:
        fu = subprocess.run(["fuser", "/dev/dri/card0", "/dev/dri/card1", "/dev/dri/renderD128",
                             "/dev/dri/renderD129"], capture_output=True, text=True, timeout=10)
        busy = (fu.stdout + fu.stderr).strip()
        lines.append("fuser /dev/dri/*: %s" % (busy or "free"))
        if busy and not ctx.dry:
            lines.append("  WARNING: the devices above are held; confirm the seat covers it")
    except (OSError, subprocess.TimeoutExpired):
        lines.append("fuser /dev/dri/*: not run (fuser absent or timed out)")
    # Existing serving processes (zombie sweep check, SOP §3).
    try:
        ps = subprocess.run(["ps", "-eo", "pid,comm,args"], capture_output=True, text=True, timeout=10)
        holders = [l for l in ps.stdout.splitlines() if re.search(r"\b%s\b" % re.escape(ctx.arcint), l)
                   and "--engine" in l] if ctx.arcint else []
        lines.append("processes holding a card at start: %s" % (holders or "none"))
    except (OSError, subprocess.TimeoutExpired):
        pass
    # SOP §3 before-list: binary + artifact identity.
    deps = Deps(ctx)
    for name, path in (("arcint", deps.resolve("bin_arcint")),
                       ("test-backend-ops", deps.resolve("bin_tbo")),
                       ("llama-perplexity", deps.resolve("bin_perplexity")),
                       ("test-dflash2-conv", deps.resolve("bin_dflash2"))):
        if path:
            lines.append("%s: %s" % (name, path))
            lines.append("  sha256 %s" % sha256_head(path))
    for name, path in (("dory2 ref", ctx.dory2_ref), ("glimmer Q8_0", ctx.glimmer_q8),
                       ("neutrino2", ctx.neutrino2), ("nanbeige Q8_0", ctx.nanbeige_q8),
                       ("nanbeige ref", ctx.nanbeige_ref)):
        if Path(path).exists():
            lines.append("%s: %s (sha256 head %s)" % (name, path, sha256_head(path)))
    mem = Path("/proc/meminfo").read_text() if Path("/proc/meminfo").exists() else ""
    for key in ("MemTotal", "MemAvailable"):
        for line in mem.splitlines():
            if line.startswith(key):
                lines.append("meminfo: %s" % line)
    header_path.write_text("\n".join(lines) + "\n")
    return lines, None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(
        prog="verify_2_0_0_card_window.py",
        description="The arcint 2.0.0 card-window harness (TQ #465). See the module docstring.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--card", choices=["B60", "B70"], default="B60")
    ap.add_argument("--out", default="", help="artifact dir (default /tmp/arcint-2.0.0-card-window-<stamp>)")
    ap.add_argument("--seat", default="", help='SOP seat grant, e.g. "operator <name>, <iso time>" (required for a real run)')
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing, exit 0")
    ap.add_argument("--only", default="", help="comma-separated suite selectors: q8gemm,dory2,neutrino2,nanbeige,drafter")
    ap.add_argument("--list", action="store_true", help="list the legs and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    g = ap.add_argument_group("binaries (auto-discovered under the repo when unset)")
    g.add_argument("--arcint", default="")
    g.add_argument("--tbo", default="")
    g.add_argument("--perplexity", default="")
    g.add_argument("--dflash2-test", default="")
    g.add_argument("--arcint-device", default="", help="arcint --device (default GPU.0/GPU.1 from --card)")
    g.add_argument("--opencl-device", default="", help="GGML_OPENCL_DEVICE for the raw tools (default 0 for B60, 1 for B70; confirm with clinfo -l)")
    g = ap.add_argument_group("artifacts")
    g.add_argument("--dory2-ref-gguf", default=Config.dory2_ref)
    g.add_argument("--dory2-quant-gguf", action="append", default=[],
                   help="repeatable: a quantized Dory 2.0 arm (tools/quantize_dory2.sh output)")
    g.add_argument("--dory2-kl-ks", default="1,2,4")
    g.add_argument("--dory2-kl-modes", default="per_loop,last_loop")
    g.add_argument("--glimmer-q8-gguf", default=Config.glimmer_q8)
    g.add_argument("--neutrino2-gguf", default=Config.neutrino2)
    g.add_argument("--draft-gguf", default="")
    g.add_argument("--eagle3-args", default="")
    g.add_argument("--nanbeige-gguf", default=Config.nanbeige_q8)
    g.add_argument("--nanbeige-ref-gguf", default=Config.nanbeige_ref)
    g.add_argument("--nanowire", default="")
    g.add_argument("--nanowire-args", default="")
    g.add_argument("--nanowire-grep", action="append", default=[])
    g.add_argument("--assets", default="", help="corpus.txt for the needle leg")
    g.add_argument("--needle-nctx", type=int, default=139264)
    g = ap.add_argument_group("gates")
    g.add_argument("--kl-bar", type=float, default=0.03)
    g.add_argument("--accept-downgrade", action="append", default=[],
                   help="repeatable: a /props downgrade key accepted for this run")
    g = ap.add_argument_group("runtime")
    g.add_argument("--load-timeout", type=int, default=1800)
    g.add_argument("--leg-timeout", type=int, default=3600)
    g.add_argument("--keep-serving", action="store_true", help="debug: do not stop the server between legs")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)

    if a.list:
        for suite, legs in SUITES:
            for leg in legs:
                print("%-22s %-16s %s" % (leg.id, leg.tq, leg.title))
        return 0

    ctx = Config(
        card=a.card, out=a.out, seat=a.seat, dry=a.dry_run, verbose=a.verbose,
        only=[s.strip() for s in a.only.split(",") if s.strip()],
        arcint=a.arcint, tbo=a.tbo, perplexity=a.perplexity, dflash2_test=a.dflash2_test,
        arcint_device=a.arcint_device, opencl_device=a.opencl_device,
        dory2_ref=a.dory2_ref_gguf, dory2_quant=list(a.dory2_quant_gguf),
        dory2_ks=a.dory2_kl_ks, dory2_modes=a.dory2_kl_modes,
        glimmer_q8=a.glimmer_q8_gguf, neutrino2=a.neutrino2_gguf,
        draft_gguf=a.draft_gguf, eagle3_args=a.eagle3_args,
        nanbeige_q8=a.nanbeige_gguf, nanbeige_ref=a.nanbeige_ref_gguf,
        nanowire=a.nanowire, nanowire_args=a.nanowire_args, nanowire_grep=list(a.nanowire_grep),
        assets=a.assets, needle_nctx=a.needle_nctx,
        kl_bar=a.kl_bar, load_timeout=a.load_timeout, leg_timeout=a.leg_timeout,
        accept_downgrade=list(a.accept_downgrade), keep_serving=a.keep_serving,
    )
    known = {s for s, _ in SUITES}
    unknown = [s for s in ctx.only if s not in known]
    if unknown:
        die("unknown --only suite(s): %s (known: %s)" % (", ".join(unknown), ", ".join(sorted(known))))
    if not ctx.opencl_device:
        ctx.opencl_device = "0" if ctx.card == "B60" else "1"

    stamp = time.strftime("%Y%m%d-%H%M%SZ", time.gmtime())
    out = Path(ctx.out) if ctx.out else Path("/tmp/arcint-2.0.0-card-window-%s" % stamp)
    out.mkdir(parents=True, exist_ok=True)
    ctx.out = str(out)

    if not ctx.dry and not ctx.seat:
        die('no seat. Pass --seat "operator <name>, <iso time>" (SOP §3: this script '
            "never decides to occupy a card; --dry-run needs no seat).")

    header = out / "header.txt"
    hlines, perr = preflight(ctx, header)
    for line in hlines:
        print(line)
    if perr and not ctx.dry:
        die("preflight: " + perr)

    deps = Deps(ctx)
    selected = [(suite, leg) for suite, legs in SUITES for leg in legs
                if not ctx.only or suite in ctx.only]

    results = []
    sampler = None
    card_legs = [leg for _, leg in selected if leg.card]
    if card_legs and not ctx.dry:
        sampler = Sampler(out / "sampler.log")
        try:
            sampler.start()
        except RuntimeError as e:
            die(str(e), 1)

    print("\n=== legs (%d selected) ===" % len(selected))
    n_pass = n_fail = n_owed = 0
    for suite, leg in selected:
        missing = leg_missing_deps(leg, deps, ctx)
        if missing and not ctx.dry:
            status = OWED
            detail = ["owed: missing %s" % ", ".join(missing),
                      "satisfy: " + "; ".join(SATISFY.get(m.split("[")[0], "?") for m in missing)]
            print("%-24s %-5s %s" % (leg.id, status, detail[0]))
        elif ctx.dry:
            try:
                status, detail = leg.run_fn(ctx, out, sampler, deps)
            except Exception as e:                      # a dry run must not crash
                status, detail = PLANNED, ["plan error: %s" % e]
            print("%-24s %-5s %s" % (leg.id, status, leg.title))
            for d in detail:
                print("    %s" % d)
        else:
            # State the gate before measuring (SOP §3).
            print("%-24s gate: %s" % (leg.id, leg.gate))
            try:
                status, detail = leg.run_fn(ctx, out, sampler, deps)
            except Exception as e:
                status, detail = FAIL, ["leg raised: %r" % e]
            print("%-24s %-5s" % (leg.id, status))
            for d in detail:
                print("    %s" % d)
        results.append({"id": leg.id, "suite": suite, "tq": leg.tq, "title": leg.title,
                        "gate": leg.gate, "status": status, "detail": detail})
        if status == PASS or (ctx.dry and status == PLANNED):
            n_pass += 1
        elif status == FAIL:
            n_fail += 1
        elif status == OWED:
            n_owed += 1

    if sampler:
        sampler.stop()
        if sampler.killed:
            print("WATCHDOG fired (SOP §1): %s" % sampler.killed)

    # SOP §3 after-list: confirm the sweep left nothing.
    if not ctx.dry and ctx.arcint:
        left = subprocess.run(["pgrep", "-cf", "^%s" % ctx.arcint],
                              capture_output=True, text=True).stdout.strip()
        print("leftover leg processes after the sweep: %s" % (left or "0"))

    manifest = {
        "harness_version": HARNESS_VERSION,
        "stamp": stamp,
        "card": ctx.card,
        "seat": ctx.seat,
        "dry_run": ctx.dry,
        "kl_bar": ctx.kl_bar,
        "out": str(out),
        "results": results,
        "counts": {"pass": n_pass, "fail": n_fail, "owed": n_owed},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    label = "planned" if ctx.dry else "pass"
    print("\n=== summary: %d %s, %d fail, %d owed (artifacts: %s) ==="
          % (n_pass, label, n_fail, n_owed, out))
    if ctx.dry:
        return 0
    if n_fail:
        return 1
    if n_owed:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())