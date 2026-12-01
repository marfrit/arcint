"""Patch 0284: T-M, the reviewed op map of the trace's analyzer.

The trace names an op by the string ggml_op_desc prints. A reader that groups nodes into work has to know which
of those names are one pointwise pass, which move bytes and which cannot be reassociated at all - and that
knowledge cannot be recovered from the trace, because the trace only says what a run did. It belongs in a file
beside the analyzer, reviewed once, keyed by the name.

  * the file parses and carries the five keys, in order (test_map_parses);
  * its entries are exactly the op names the writer can print, and no name twice (test_keys_are_the_ops);
  * every entry is well-formed for its class: order_free and arity belong to a pointwise op, cast to a layout
    one (test_classes_and_flags);
  * the entries the review settled are those values (test_reviewed_entries) - the four GELU variants and XIELU
    pointwise and order-free, ADD1 pointwise of two, CPY layout with cast, ROPE / SITU / SWIGLU opaque,
    SSM_CONV a contraction.

Run: LLAMA_SRC=<the applied llama tree> python3 -I -B tests/python/test_fusionator_opmap.py
The map comes with the commit after this branch's; a tree that is not named is a failure, never a skip.
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path

ARC_ROOT = Path(__file__).resolve().parents[2]
MAP = ARC_ROOT / "contrib" / "fusionator" / "ggml-opmap.json"

CLASSES = ("pointwise", "layout", "reduction", "contraction", "attention", "gather", "opaque")

REVIEWED = {
    "GELU":       {"class": "pointwise", "order_free": True, "arity": 1},
    "GELU_QUICK": {"class": "pointwise", "order_free": True, "arity": 1},
    "GELU_ERF":   {"class": "pointwise", "order_free": True, "arity": 1},
    "XIELU":      {"class": "pointwise", "order_free": True, "arity": 1},
    "ADD1":       {"class": "pointwise", "order_free": True, "arity": 2},
    "CPY":        {"class": "layout", "cast": True},
    "ROPE":       {"class": "opaque"},
    "SITU":       {"class": "opaque"},
    "SWIGLU":     {"class": "opaque"},
    "SSM_CONV":   {"class": "contraction"},
}


def parse(text):
    """Strict JSON: a repeated key and a NaN / Infinity are refusals, and key order is kept."""
    def pairs(lst):
        keys = [k for k, _ in lst]
        if len(set(keys)) != len(keys):
            raise AssertionError("repeated key: " + ", ".join(sorted(set(k for k in keys if keys.count(k) > 1))))
        return lst

    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda c: (_ for _ in ()).throw(AssertionError("not a number: " + c)))


def as_dict(lst):
    return dict(lst)


def llama_root():
    raw = os.environ.get("LLAMA_SRC") or ""
    if not raw:
        raise AssertionError("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    if not (root / "ggml" / "src" / "ggml.c").exists():
        raise AssertionError("LLAMA_SRC names no llama tree with ggml/src/ggml.c")
    return root


def op_names(root):
    """The names ggml_op_desc can print: the three source arrays, without the two placeholder entries."""
    text = (root / "ggml" / "src" / "ggml.c").read_text(encoding="utf-8", errors="replace")
    out = []
    for name in ("GGML_OP_NAME", "GGML_UNARY_OP_NAME", "GGML_GLU_OP_NAME"):
        m = re.search(r"static const char \* %s\[[^\]]*\] = \{(.*?)\};" % name, text, re.DOTALL)
        if not m:
            raise AssertionError("%s is not in %s" % (name, "ggml/src/ggml.c"))
        got = re.findall(r'"([^"]*)"', m.group(1))
        if name == "GGML_OP_NAME":
            got = [g for g in got if g not in ("UNARY", "GLU")]
        out += got
    return out


class OpMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = llama_root()

    def load(self):
        """The map as pairs, or a failure naming the file: this cell never skips."""
        if not MAP.exists():
            self.fail("%s does not exist" % MAP.relative_to(ARC_ROOT))
        return parse(MAP.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- M1

    def test_map_parses(self):
        problems = []
        if not MAP.exists():
            problems.append("%s does not exist" % MAP.relative_to(ARC_ROOT))
            self.assertEqual(problems, [])
            return
        try:
            top = parse(MAP.read_text(encoding="utf-8"))
        except Exception as e:
            self.assertEqual(["the map is not strict JSON: %s" % e], [])
            return
        keys = [k for k, _ in top]
        if keys != ["schema", "version", "producer", "note", "ops"]:
            problems.append("top-level keys %s, expected schema, version, producer, note, ops in this order"
                            % keys)
        d = as_dict(top)
        if d.get("schema") != "fusionator-opmap":
            problems.append("schema %r, expected fusionator-opmap" % (d.get("schema"),))
        if d.get("version") != "1.0":
            problems.append("version %r, expected 1.0" % (d.get("version"),))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- M2

    def test_keys_are_the_ops(self):
        d = as_dict(self.load())
        if "ops" not in d:
            self.assertEqual(["the map has no ops key"], [])
            return
        want = op_names(self.root)
        got = [k for k, _ in d["ops"]]
        problems = []
        if len(set(want)) != len(want):
            problems.append("ggml.c names an op twice: %s"
                            % ", ".join(sorted({w for w in want if want.count(w) > 1})))
        if len(set(got)) != len(got):
            problems.append("the map names an op twice: %s"
                            % ", ".join(sorted({g for g in got if got.count(g) > 1})))
        missing = [w for w in want if w not in set(got)]
        extra = [g for g in got if g not in set(want)]
        if missing or extra:
            problems.append("%d names the writer can print are not in the map (%s); %d names of the map are not "
                            "op names (%s)" % (len(missing), ", ".join(missing) or "none",
                                               len(extra), ", ".join(extra) or "none"))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- M3

    def test_classes_and_flags(self):
        d = as_dict(self.load())
        problems = []
        for k, v in d.get("ops") or []:
            e = as_dict(v)
            cls = e.get("class")
            if cls not in CLASSES:
                problems.append("%s: class %r, expected one of %s" % (k, cls, ", ".join(CLASSES)))
                continue
            if cls == "pointwise":
                if "order_free" not in e or not isinstance(e["order_free"], bool):
                    problems.append("%s: a pointwise entry needs order_free as a bool" % k)
                if e.get("arity") not in (1, 2):
                    problems.append("%s: a pointwise entry needs arity 1 or 2, has %r" % (k, e.get("arity")))
            else:
                for flag in ("order_free", "arity"):
                    if flag in e:
                        problems.append("%s: %s on a %s entry" % (k, flag, cls))
            if "cast" in e and (cls != "layout" or not isinstance(e["cast"], bool)):
                problems.append("%s: cast belongs to a layout entry, as a bool (%s here)" % (k, cls))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- M4

    def test_reviewed_entries(self):
        d = as_dict(self.load())
        ops = as_dict(d.get("ops") or [])
        problems = []
        for name, want in REVIEWED.items():
            got = ops.get(name)
            if isinstance(got, list):
                got = as_dict(got)
            if got is None:
                problems.append("%s is not in the map" % name)
            elif got != want:
                problems.append("%s is %s, expected %s" % (name, json.dumps(got), json.dumps(want)))
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
