#!/usr/bin/env python3
"""--tool-call-cut on the served stub (DESIGN-190 section 4.2, rows R1 and R2).

usage: test_toolcut_served.py <arcint binary>

The stub's reply ends in a complete call to the first declared tool, in the Qwen
JSON form, with empty arguments (src/exec/backend_stub.cpp, synthesise), and the
stub stops at max_tokens with Length: a small budget cuts that call on the real
HTTP path. Two servers run: the default (--tool-call-cut item) and
--tool-call-cut text.

R1, the cut sweep: every cap from the uncapped length T down to max(16, T - 40),
on the four routes (Responses and chat, streamed and not). A cap that ends the
text after the name's closing quote gives the cut call: Responses an incomplete
function_call as the last item of an incomplete response (max_output_tokens),
the message before it completed; chat the call as the last tool_calls entry and
finish_reason "length"; its arguments a prefix of the stub's "{}"; no opener in
any answer text. Every cap before that gives the text arm's answer. The four
routes agree per cap.

R2, the revert arm: the text server's frames equal the item server's at every
cap before the name is complete, and at every later cap are the base's shape
(the markup in the answer, no call). With ARCINT_TOOLCUT_BASE naming an arcint
binary of the base before the switch, the text server's normalised frames equal
that binary's at every cap (R2b); without it that case is skipped and says so.

Standard library only; device-free.
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest

BIN = None
OPEN = "<" + "tool" + "_call" + ">"   # the Qwen opener, built from parts
TOOLS_RESP = [{"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {}}}]
TOOLS_CHAT = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}}}]
IDS = re.compile(r'"(id|item_id|response_id|previous_response_id)":"(?!call_)[^"]*"')
TIMES = re.compile(r'"(created|created_at|completed_at)":[0-9]+')


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, binary, extra):
        self.port = free_port()
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([binary, "--stub", "--port", str(self.port)] + extra,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 20
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log.seek(0)
                raise RuntimeError("the server exited at start (%s): %s"
                                   % (" ".join(extra) or "default", self.log.read().decode(errors="replace")))
            try:
                if self.get("/health")[0] == 200:
                    return
            except OSError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("the server did not answer /health")

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def responses_body(cap, stream):
    b = {"model": "stub", "input": "read it", "tools": TOOLS_RESP, "stream": stream}
    if cap is not None:
        b["max_output_tokens"] = cap
    return b


def chat_body(cap, stream):
    b = {"model": "stub", "messages": [{"role": "user", "content": "read it"}], "tools": TOOLS_CHAT, "stream": stream}
    if cap is not None:
        b["max_tokens"] = cap
    return b


def normalise(raw):
    text = raw.decode("utf-8")
    text = IDS.sub(lambda m: '"%s":"X"' % m.group(1), text)
    return TIMES.sub(lambda m: '"%s":0' % m.group(1), text)


def sse_payloads(raw):
    out = []
    for frame in raw.decode("utf-8").split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append(json.loads(line[6:]))
    return out


def view_resource(res):
    """status, reason, and per item: type, status, name, arguments, text"""
    items = []
    for it in res.get("output") or []:
        text = ""
        if it.get("type") == "message" and it.get("content"):
            text = it["content"][0].get("text", "")
        items.append((it.get("type"), it.get("status"), it.get("name", ""), it.get("arguments", ""), text))
    reason = (res.get("incomplete_details") or {}).get("reason", "")
    return {"status": res.get("status"), "reason": reason, "items": items}


def run_route(srv, route, cap):
    """(raw bytes, view) of one request; the view is route-independent where the routes agree"""
    if route.startswith("responses"):
        stream = route.endswith("stream")
        status, raw = srv.post("/v1/responses", responses_body(cap, stream))
        if status != 200:
            raise AssertionError("%s cap %s: HTTP %d %s" % (route, cap, status, raw[:300]))
        if not stream:
            res = json.loads(raw)
            deltas = None
        else:
            events = sse_payloads(raw)
            res = None
            deltas = ""
            for ev in events:
                if ev.get("type") in ("response.completed", "response.incomplete"):
                    res = ev["response"]
                if ev.get("type") == "response.output_text.delta":
                    deltas += ev.get("delta", "")
            if res is None:
                raise AssertionError("%s cap %s: no terminal event" % (route, cap))
        v = view_resource(res)
        v["deltas"] = deltas
        return raw, v
    stream = route.endswith("stream")
    status, raw = srv.post("/v1/chat/completions", chat_body(cap, stream))
    if status != 200:
        raise AssertionError("%s cap %s: HTTP %d %s" % (route, cap, status, raw[:300]))
    if not stream:
        choice = json.loads(raw)["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        calls = [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []]
        finish = choice["finish_reason"]
    else:
        content, calls, finish = "", [], None
        for ch in sse_payloads(raw):
            if not ch.get("choices"):
                continue
            c0 = ch["choices"][0]
            d = c0.get("delta") or {}
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                calls.append((tc["id"], tc["function"]["name"], tc["function"]["arguments"]))
            if c0.get("finish_reason"):
                finish = c0["finish_reason"]
    return raw, {"content": content, "calls": calls, "finish": finish}


ROUTES = ["responses", "responses_stream", "chat", "chat_stream"]


class ToolCutServed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.item = Server(BIN, [])
        try:
            cls.text = Server(BIN, ["--tool-call-cut", "text"])
        except Exception:
            cls.item.stop()
            raise
        _, full = run_route(cls.item, "responses", None)
        _, raw = cls.item.post("/v1/responses", responses_body(None, False))
        cls.T = json.loads(raw)["usage"]["output_tokens"]
        _, raw = cls.item.post("/v1/chat/completions", chat_body(None, False))
        cls.T_chat = json.loads(raw)["usage"]["completion_tokens"]
        cls.full = full
        cls.caps = list(range(cls.T, max(16, cls.T - 40) - 1, -1))

    @classmethod
    def tearDownClass(cls):
        cls.item.stop()
        cls.text.stop()

    def raw_text(self, cap):
        """the turn's text at this cap, from the text arm: the chat answer holds the markup when no call parsed"""
        _, v = run_route(self.text, "chat", cap)
        return v["content"]

    def test_r0_the_uncapped_turn_is_one_complete_call(self):
        self.assertEqual(self.T, self.T_chat, "the two routes render the same prompt")
        self.assertEqual(self.full["status"], "completed")
        self.assertEqual(self.full["items"][-1][:4], ("function_call", "completed", "read_file", "{}"))
        self.assertGreater(len(self.caps), 30)

    def test_r1_the_cut_sweep(self):
        named_caps = 0
        text_caps = 0
        for cap in self.caps:
            raw = self.raw_text(cap)
            views = {r: run_route(self.item, r, cap)[1] for r in ROUTES}
            # the four routes agree
            self.assertEqual(views["responses"]["items"], views["responses_stream"]["items"], cap)
            self.assertEqual(views["chat"]["calls"], views["chat_stream"]["calls"], cap)
            self.assertEqual(views["chat"]["finish"], views["chat_stream"]["finish"], cap)
            self.assertEqual(views["chat"]["content"], views["chat_stream"]["content"], cap)
            if cap == self.T:
                self.assertEqual(views["responses"]["status"], "completed")
                self.assertEqual(views["chat"]["finish"], "tool_calls")
                continue
            at = raw.find(OPEN)
            named = at >= 0 and raw[at:].find('"name": "read_file"') >= 0
            if not named:
                text_caps += 1
                tview = {r: run_route(self.text, r, cap)[1] for r in ROUTES}
                for r in ROUTES:
                    self.assertEqual(views[r], tview[r], "cap %d %s: before the name the item arm is the text arm" % (cap, r))
                self.assertEqual(views["chat"]["calls"], [], cap)
                continue
            named_caps += 1
            after = raw[at:].split('"arguments": ', 1)
            raw_args = after[1] if len(after) == 2 else ""
            prose = raw[:at]
            ritems = views["responses"]["items"]
            self.assertEqual(views["responses"]["status"], "incomplete", cap)
            self.assertEqual(views["responses"]["reason"], "max_output_tokens", cap)
            self.assertEqual(ritems[-1][:3], ("function_call", "incomplete", "read_file"), cap)
            args = ritems[-1][3]
            self.assertTrue("{}".startswith(args), (cap, args))
            self.assertTrue(raw_args.startswith(args), (cap, args, raw_args))
            self.assertTrue(len(args) == 2 or args == raw_args.rstrip(), (cap, args, raw_args))
            self.assertEqual([i[1] for i in ritems[:-1]], ["completed"] * (len(ritems) - 1), cap)
            self.assertEqual(ritems[0][0], "message", cap)
            self.assertEqual(ritems[0][4], prose, cap)
            self.assertEqual(views["responses_stream"]["deltas"], prose, cap)
            for r in ("chat", "chat_stream"):
                self.assertEqual(views[r]["finish"], "length", (cap, r))
                self.assertEqual(len(views[r]["calls"]), 1, (cap, r))
                self.assertEqual(views[r]["calls"][-1][1:], ("read_file", args), (cap, r))
                self.assertEqual(views[r]["content"], prose, (cap, r))
                self.assertNotIn("<" + "tool", views[r]["content"], (cap, r))
        self.assertGreater(named_caps, 10)
        self.assertGreater(text_caps, 10)

    def test_r2a_the_text_arm_is_the_base_shape(self):
        for cap in self.caps:
            if cap == self.T:
                continue
            raw = self.raw_text(cap)
            at = raw.find(OPEN)
            named = at >= 0 and raw[at:].find('"name": "read_file"') >= 0
            for r in ROUTES:
                item_raw, _ = run_route(self.item, r, cap)
                text_raw, tv = run_route(self.text, r, cap)
                if not named:
                    self.assertEqual(normalise(item_raw), normalise(text_raw), "cap %d %s" % (cap, r))
                    continue
                if r.startswith("chat"):
                    self.assertEqual(tv["finish"], "length", (cap, r))
                    self.assertEqual(tv["calls"], [], (cap, r))
                    self.assertIn(OPEN, tv["content"], (cap, r))
                else:
                    self.assertEqual(tv["status"], "incomplete", (cap, r))
                    self.assertEqual([i[0] for i in tv["items"]], ["message"], (cap, r))
                    self.assertEqual(tv["items"][0][1], "incomplete", (cap, r))
                    self.assertIn(OPEN, tv["items"][0][4], (cap, r))

    def test_r2b_the_text_arm_equals_the_base_binary(self):
        base = os.environ.get("ARCINT_TOOLCUT_BASE", "")
        if not base:
            self.skipTest("ARCINT_TOOLCUT_BASE is not set: the byte comparison against the base binary did not run")
        srv = Server(base, [])
        try:
            for cap in [None] + self.caps:
                for r in ROUTES:
                    text_raw, _ = run_route(self.text, r, cap)
                    base_raw, _ = run_route(srv, r, cap)
                    self.assertEqual(normalise(text_raw), normalise(base_raw), "cap %s %s" % (cap, r))
        finally:
            srv.stop()


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.access(sys.argv[1], os.X_OK):
        sys.exit("usage: test_toolcut_served.py <arcint binary>")
    BIN = sys.argv.pop(1)
    unittest.main(verbosity=2)
