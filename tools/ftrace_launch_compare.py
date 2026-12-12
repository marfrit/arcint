#!/usr/bin/env python3
"""0276: compare the Fusionator trace's launch counts with the independent LD_PRELOAD counter.

The trace attributes every device launch of a graph to the node that caused it, and the adapter's
card row claims that nothing is missed. This tool is the claim, made checkable: it reads the trace
(the producer's side) and the counter's file (tests/ftrace/cl_launch_count.c, the driver's side),
and prints one line per kernel name.

  ftrace_launch_compare.py TRACE COUNTS [--outside-graph NAME]...

Trace side, per name: a node record with `ggml.kernels` contributes those counts; otherwise a
non-null `kernel` contributes `launches` (default 1); every `ggml.unattributed_launches` object
(the launches inside graph_compute outside the node loop) is added too.

A name the coordinator traced to a function the audit classes `outside-graph` is passed with
--outside-graph: it passes when the trace counts it 0, because the trace does not belong to a node
there; a trace count above 0 for such a name is a difference.

Output: `<name>\\tshim=<a>\\ttrace=<b>\\t<ok|DIFF|outside>` sorted bytewise, then
`launch compare: <n> names, <d> differ: PASS|FAIL`. rc 0 pass, 1 differ, 2 unusable input.
"""
import json
import sys

MAGIC = "# cl_launch_count v1"


def bad(reason):
    print("launch compare: %s" % reason)
    return 2


def read_counts(path):
    """The counter's file: (started, {name: count})."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
    except OSError as e:
        return None, "cannot read %s (%s)" % (path, e.strerror)
    if not lines or lines[0] != MAGIC:
        return None, "%s is not a counter file (no %r header)" % (path, MAGIC)
    if len(lines) > 1 and lines[1] == "#not-started":
        return False, None
    counts = {}
    for l in lines[1:]:
        if l.startswith("#"):
            continue
        parts = l.split("\t")
        if len(parts) != 2:
            return None, "malformed counter line %r" % l
        try:
            counts[parts[0]] = int(parts[1])
        except ValueError:
            return None, "counter value of %r is not a number" % parts[0]
    return True, counts


def read_trace(path):
    """The trace's side: {name: count}."""
    trace = {}

    def add(name, n):
        trace[name] = trace.get(name, 0) + n

    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError as e:
                    return None, "line %d is not JSON (%s)" % (i, e)
                if not isinstance(rec, dict):
                    return None, "line %d is not an object" % i
                obj = rec.get("ggml.kernels")
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if not isinstance(v, int) or v < 0:
                            return None, "line %d: ggml.kernels[%r] is not a count" % (i, k)
                        add(k, v)
                elif rec.get("record") == "node" and rec.get("kernel") is not None:
                    k = rec.get("kernel")
                    if not isinstance(k, str):
                        return None, "line %d: kernel is not a name" % i
                    n = rec.get("launches", 1)
                    if not isinstance(n, int) or n < 0:
                        return None, "line %d: launches is not a count" % i
                    add(k, n)
                obj = rec.get("ggml.unattributed_launches")
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if not isinstance(v, int) or v < 0:
                            return None, "line %d: ggml.unattributed_launches[%r] is not a count" % (i, k)
                        add(k, v)
    except OSError as e:
        return None, "cannot read %s (%s)" % (path, e.strerror)
    return trace, None


def main(argv):
    if len(argv) - 1 < 2:
        return bad("usage: ftrace_launch_compare.py TRACE COUNTS [--outside-graph NAME]...")
    outside = []
    rest = argv[1:]
    i = 0
    pos = []
    while i < len(rest):
        if rest[i] == "--outside-graph":
            if i + 1 >= len(rest):
                return bad("--outside-graph needs a name")
            outside.append(rest[i + 1])
            i += 2
            continue
        pos.append(rest[i])
        i += 1
    if len(pos) != 2:
        return bad("expected exactly TRACE and COUNTS, got %d arguments" % len(pos))
    trace, why = read_trace(pos[0])
    if trace is None:
        return bad(why)
    started, counts = read_counts(pos[1])
    if started is False:
        print("launch compare: the counter never started (the trace file was not opened)")
        return 2
    if counts is None:
        return bad(why)
    names = sorted(set(list(trace.keys()) + list(counts.keys())))
    differ = 0
    for n in names:
        a = counts.get(n, 0)
        b = trace.get(n, 0)
        if n in outside:
            state = "outside" if b == 0 else "DIFF"
        else:
            state = "ok" if a == b else "DIFF"
        if state == "DIFF":
            differ += 1
        print("%s\tshim=%d\ttrace=%d\t%s" % (n, a, b, state))
    print("launch compare: %d names, %d differ: %s" % (len(names), differ, "PASS" if not differ else "FAIL"))
    return 0 if not differ else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
