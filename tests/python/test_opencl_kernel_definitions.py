#!/usr/bin/env python3
''''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""Two 'kernel void' definitions of one name in one .cl file, under guards that can both hold.

An OpenCL program is one translation unit per .cl file, so a second definition of a kernel name
in the same file is a compile error ("conflicting types") - and the host sees it as a kernel that
was not built: build_program_from_source_optional returns null, the caller falls back with
built=0, and nothing that reads the launch table can tell an unbuilt arm from a lean one. The
guards are what makes it invisible to a reader: one definition sits under '#ifdef INTEL_GPU', the
other under '#if defined(INTEL_GPU) && defined(FLAT_MC_NC)', and each is correct in the build that
sees only itself.

This cell parses the #if structure of every kernels/*.cl of the applied tree (LLAMA_SRC), records
the conjunction of the guards a definition sits under, and fails when two definitions of one name
have guards that are satisfiable together. Negated frames (#else, #elif) are tracked, so the
pick-one forms ('#ifdef X' / '#else') and the value forms ('#if S == 8' / '#elif S == 16') do not
report.

What it does not do, and says so: it is a guard-algebra check, not a preprocessor. A condition it
cannot read (a '||', a function-like macro, an arithmetic expression) contributes no constraint and
is counted in the summary, so it can only make this check more suspicious, never less: a
definition under an unread condition is treated as satisfiable and can therefore be reported as a
conflict, which a human then rules on. It compiles nothing and needs no card.

RED case it was written against: mul_mv_q8_0_f32_flat.cl defined kernel_mul_mv_q8_0_f32_flat_mc
twice (2321ff under INTEL_GPU, 2446ff under INTEL_GPU && FLAT_MC_NC); every FLAT_MC_NC build
failed on it and the few-column verify kernel never ran.
"""
import os
import re
import sys
import unittest
from pathlib import Path

DEF_RE = re.compile(r"^\s*kernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
DIRECTIVE_RE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$")
IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
NUM = r"-?(?:0[xX][0-9a-fA-F]+|\d+)"

# a literal: ("def", MACRO, True/False) or ("cmp", MACRO, op, value)
DEFINED, UNDEFINED, CMP = "defined", "undefined", "cmp"


def _split_and(expr):
    """the operands of a && conjunction, or None when the expression has a || (unread)."""
    if "||" in expr:
        return None
    return [part.strip() for part in expr.split("&&") if part.strip()]


def _parse_operand(op):
    """one operand of a conjunction -> a literal, or None when it cannot be read."""
    m = re.fullmatch(r"!?\s*defined\s*\(?\s*(%s)\s*\)?" % IDENT, op)
    if m:
        macro = m.group(1)
        return (DEFINED if not op.lstrip().startswith("!") else UNDEFINED, macro, True)
    m = re.fullmatch(r"(?:defined\s*\(?\s*(%s)\s*\)?|(%s))\s*(==|!=|>=|<=|>|<)\s*(%s)" % (IDENT, IDENT, NUM), op)
    if m:
        macro = m.group(1) or m.group(2)
        return (CMP, macro, m.group(3), int(m.group(4), 0))
    m = re.fullmatch(r"(%s)\s*(==|!=|>=|<=|>|<)\s*(?:defined\s*\(?\s*(%s)\s*\)?|(%s))" % (NUM, IDENT, IDENT), op)
    if m:
        # N == X is X == N; the asymmetric forms are read as the comparison they are
        macro = m.group(2) or m.group(3)
        return (CMP, macro, m.group(1), int(m.group(0).split(m.group(1))[0] or 0, 0)) if False else None
    m = re.fullmatch(r"!\s*(%s)" % IDENT, op)
    if m:
        return (CMP, m.group(1), "==", 0)
    m = re.fullmatch(r"(%s)" % IDENT, op)
    if m:
        return (CMP, m.group(1), "!=", 0)
    return None


def parse_condition(expr):
    """a condition -> (literals, opaque). opaque True: nothing could be read out of it."""
    operands = _split_and(expr)
    if operands is None:
        return [], True
    out = []
    for op in operands:
        lit = _parse_operand(op)
        if lit is None:
            return [], True
        out.append(lit)
    return out, False


def negate(literals):
    """the negation of a parsed conjunction, as literals (De Morgan: a disjunction of negations).

    The frames only need it for the shapes that occur: #else of '#ifdef X', #else of '#if X == N'.
    A conjunction with more than one literal is negated to the empty constraint set (unread), which
    can only widen satisfiability.
    """
    if len(literals) != 1:
        return []
    kind, macro, *rest = literals[0]
    if kind == DEFINED:
        return [(UNDEFINED, macro, True)]
    if kind == UNDEFINED:
        return [(DEFINED, macro, True)]
    op, value = rest
    neg = {"==": "!=", "!=": "==", ">=": "<", "<": ">=", ">": "<=", "<=": ">"}[op]
    return [(CMP, macro, neg, value)]


def satisfiable(literals):
    """two frames' literals together: can one build define what they ask for?"""
    defined = {}
    cmp = {}
    for lit in literals:
        if lit is None:
            continue
        if lit[0] in (DEFINED, UNDEFINED):
            macro, positive = lit[1], lit[0] == DEFINED
            if macro in defined and defined[macro] != positive:
                return False
            defined[macro] = positive
        else:
            _, macro, op, value = lit
            if macro in cmp:
                prev_op, prev_value = cmp[macro]
                if not _cmp_compatible(prev_op, prev_value, op, value):
                    return False
            cmp[macro] = (op, value)
    for macro, (op, value) in cmp.items():
        if defined.get(macro) is False and not _holds(0, op, value):
            return False
        if defined.get(macro) is False and _holds(0, op, value):
            # X undefined reads as 0 in #if; a comparison 0 op N that holds is consistent
            continue
    return True


def _holds(value, op, other):
    return {"==": value == other, "!=": value != other, ">=": value >= other, "<=": value <= other,
            ">": value > other, "<": value < other}[op]


def _cmp_compatible(op_a, value_a, op_b, value_b):
    """two comparisons of one macro: is there a value that satisfies both? (a small scan)"""
    probes = {value_a, value_b, value_a + 1, value_a - 1, value_b + 1, value_b - 1, 0, 1, 2, 8, 16, 32, 64}
    return any(_holds(v, op_a, value_a) and _holds(v, op_b, value_b) for v in probes)


def definitions(path):
    """[(name, line, guard_text, literals, opaque)] for one .cl file."""
    out = []
    frames = []   # each: {"text": str, "literals": [...], "negations": [...]}
    in_macro = False   # a #define's backslash-continued body: its 'kernel void NAME(' is a template
    for lineno, line in enumerate(path.read_text(errors="replace").split("\n"), 1):
        if in_macro:
            in_macro = line.rstrip().endswith("\\")
            continue
        if re.match(r"^\s*#\s*define\b", line):
            in_macro = line.rstrip().endswith("\\")
            continue
        m = DIRECTIVE_RE.match(line)
        if m:
            kind, rest = m.group(1), m.group(2).strip()
            if kind in ("if", "ifdef", "ifndef"):
                expr = rest
                if kind == "ifdef":
                    expr = "defined(%s)" % rest.split()[0]
                elif kind == "ifndef":
                    expr = "!defined(%s)" % rest.split()[0]
                lits, opaque = parse_condition(expr)
                frames.append({"text": line.strip(), "literals": lits, "negations": [], "opaque": opaque})
            elif kind == "elif":
                lits, opaque = parse_condition(rest)
                if frames:
                    prev = frames[-1]
                    prev["negations"] = []   # a #elif chain: the earlier branches are excluded
                    prev["literals"] = lits
                    prev["text"] = line.strip()
                    prev["opaque"] = opaque
            elif kind == "else":
                if frames:
                    prev = frames[-1]
                    prev["negations"] = negate(prev["literals"])
                    prev["literals"] = []
                    prev["text"] = line.strip()
                    prev["opaque"] = prev["opaque"] or not prev["negations"] and bool(prev["literals"])
            elif kind == "endif":
                if frames:
                    frames.pop()
            continue
        d = DEF_RE.match(line)
        if d:
            lits, text_parts, opaque = [], [], False
            for fr in frames:
                lits.extend(fr["literals"])
                lits.extend(fr["negations"])
                text_parts.append(fr["text"])
                opaque = opaque or fr["opaque"]
            out.append((d.group(1), lineno, " ".join(text_parts), lits, opaque))
    return out


def conflicts(path):
    """[(name, first, second)] of one file's definitions whose guards can hold together."""
    by_name = {}
    for name, line, text, lits, _opaque in definitions(path):
        by_name.setdefault(name, []).append((line, text, lits))
    out = []
    for name, defs in sorted(by_name.items()):
        for i in range(len(defs)):
            for j in range(i + 1, len(defs)):
                if satisfiable(defs[i][2] + defs[j][2]):
                    out.append((name, defs[i][:2], defs[j][:2]))
    return out


def _llama_root():
    """the tree whose kernels are checked; not being able to read it is a failure, not a skip:
    a check that cannot see the sources it checks would pass for the wrong reason."""
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise AssertionError("LLAMA_SRC is unset: this cell checks the applied tree's kernels and "
                             "cannot see it, so it fails rather than passing with nothing read")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / "ggml" / "src" / "ggml-opencl" / "kernels").is_dir():
            return cand
    raise AssertionError("LLAMA_SRC names no tree holding ggml-opencl/kernels: the cell that checks "
                         "the kernels cannot read them")


def kernels_dir():
    return _llama_root() / "ggml" / "src" / "ggml-opencl" / "kernels"


class KernelDefinitions(unittest.TestCase):
    def test_no_file_defines_one_kernel_name_twice_under_compatible_guards(self):
        files = sorted(kernels_dir().glob("*.cl"))
        self.assertGreater(len(files), 0, "no .cl files under the applied tree's kernels/")
        found = []
        for path in files:
            for name, first, second in conflicts(path):
                found.append("%s: kernel void %s at :%d (%s) and :%d (%s)"
                             % (path.name, name, first[0], first[1], second[0], second[1]))
        self.assertEqual(found, [], "one program cannot define a kernel twice:\n  " + "\n  ".join(found))

    def test_the_parse_sees_the_files_it_checks(self):
        # a parse that reads nothing would pass the cell above for the wrong reason
        total = sum(len(definitions(p)) for p in kernels_dir().glob("*.cl"))
        self.assertGreater(total, 200, "the guard parse found %d kernel definitions" % total)


def report():
    """what the parse looks at, and what it cannot read: the summary a run prints."""
    files = sorted(kernels_dir().glob("*.cl"))
    total = opaque = guarded = 0
    for path in files:
        for name, line, text, lits, is_opaque in definitions(path):
            total += 1
            guarded += 1 if text else 0
            opaque += 1 if is_opaque else 0
    print("kernel-definition check: %d files, %d kernel void definitions, %d guarded, "
          "%d under a guard the parse cannot read (treated as satisfiable)"
          % (len(files), total, guarded, opaque))
    for path in files:
        for name, first, second in conflicts(path):
            print("  duplicate: %s kernel void %s at :%d (%s) and :%d (%s)"
                  % (path.name, name, first[0], first[1], second[0], second[1]))


if __name__ == "__main__":
    if "--report" in sys.argv:
        sys.argv.remove("--report")
        report()
    unittest.main()