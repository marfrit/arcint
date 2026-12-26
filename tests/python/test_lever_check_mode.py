#!/usr/bin/env python3
'''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""The lever check mode (TQ #302) reports the tracked levers and changes no default.

The check mode is `--check-levers` (the report on stdout, then exit) and
`ARCINT_CHECK_LEVERS=1` (the same report in the boot log); both read
src/util/lever_report.cpp's registry and the environment, and neither writes a
default, an environment variable or a config. The rule this cell holds:

  * the registry carries every pin of tests/python/test_lever_defaults.py at
    its shipped value - the report's default state is the audited default, name
    for name, number for number, in both directions (no pin missing from the
    registry, no phantom in it). The lever cell holds its pins against the
    applied tree's own defaults; this cell holds the registry against the pins,
    so a registry default that drifts is red here and a tree default that drifts
    is red there;
  * every default-on pin is in the registry: the report covers every default-on
    lever, the set the check mode exists for;
  * the ARCINT_* entries are arcint's four default-on serving knobs, pinned here
    at their parse sites (file and statement each, as test_new_switch_defaults.py
    does) at the value their unset variable must resolve;
  * no tracked lever carries a CLI door today: every registry entry's CLI column
    is empty, the registry module writes no environment (a report that could set
    a lever would not be read-only), and a decision that gives a knob a flag
    updates this cell with the decision;
  * the mode is wired: --check-levers parses in src/config.cpp and exits in
    src/main.cpp before any load, ARCINT_CHECK_LEVERS logs the report at boot,
    and docs/switches.md carries the variable's row;
  * the built binary (when the caller hands it one with --arcint) reports exactly
    this: at --check-levers, one line a lever with its shipped setting and source
    `default` with the variables unset, and `env` with its raw text when the
    environment sets one.

Device-free: source text and the binary's stdout; no card, no model, and no
serving build (--check-levers reads the environment and the registry, nothing
else, so the stub binary answers it too).
"""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_SRC = ROOT / "src" / "util" / "lever_report.cpp"
LEVER_REPORT_H = ROOT / "src" / "util" / "lever_report.h"
MAIN = ROOT / "src" / "main.cpp"
CONFIG = ROOT / "src" / "config.cpp"
CONFIG_H = ROOT / "src" / "config.h"
SWITCHES = ROOT / "docs" / "switches.md"
BACKEND = ROOT / "src" / "exec" / "backend_llama.cpp"
SAMPLER = ROOT / "src" / "core" / "sampler.cpp"
DFLASH = ROOT / "src" / "exec" / "llama_dflash.cpp"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_lever_defaults as tld  # noqa: E402  the lever cell's pins, imported not copied

# one registry row: {"NAME", value, Kind::K} with the optional CLI flag column
REGISTRY_ROW_RE = re.compile(r'\{\s*"([A-Z0-9_]+)"\s*,\s*(-?\d+)\s*,\s*Kind::(\w+)'
                             r'(?:\s*,\s*"([^"]*)")?\s*\}')

# arcint's own default-on serving knobs: the value the registry must carry, and
# the parse that decides it (file, statement, the value an unset variable yields)
ARCINT_PINS = {
    "ARCINT_GREEDY_DEVICE": (BACKEND,
                             'getenv("ARCINT_GREEDY_DEVICE"); return e == nullptr || std::atoi(e) != 0; }();', 1),
    "ARCINT_LOGITS_INPLACE": (BACKEND,
                              'getenv("ARCINT_LOGITS_INPLACE"); return e == nullptr || std::atoi(e) != 0; }();', 1),
    "ARCINT_DFLASH_FEAT_DEV": (DFLASH,
                               'bool want_dev = dev_env != nullptr ? std::atoi(dev_env) != 0 : ARCINT_DFLASH_FEAT_DEV_DEFAULT != 0;', 1),
    "ARCINT_ARGMAX_SIMD": (SAMPLER,
                           'return (e == nullptr || std::atoi(e) != 0) && __builtin_cpu_supports("avx2");', 1),
}

READS = ("table", "parse", "threshold", "arcint")


def _pop_arcint():
    """--arcint PATH from the argv, taken out before unittest's own parser sees it."""
    argv = sys.argv[1:]
    if "--arcint" not in argv:
        return None
    at = argv.index("--arcint")
    if at + 1 >= len(argv):
        raise SystemExit("--arcint needs a path")
    path = argv[at + 1]
    del sys.argv[at:at + 2]
    return path


ARCINT_BINARY = _pop_arcint()


def norm(text):
    return " ".join(text.split())


def registry_rows():
    """name -> (value, kind, cli_flag) of src/util/lever_report.cpp's registry, in file order."""
    text = REGISTRY_SRC.read_text()
    at = text.find("registry()")
    if at < 0:
        raise AssertionError("lever_report.cpp has no registry(): the report has no tracked set")
    start = text.index("{", at)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                body = text[start:i + 1]
                break
    else:
        raise AssertionError("registry()'s body is not closed")
    rows = REGISTRY_ROW_RE.findall(body)
    if not rows:
        raise AssertionError("registry() carries no rows")
    out = {}
    for name, value, kind, cli in rows:
        if name in out:
            raise AssertionError("the registry carries %s twice: the report would answer it twice" % name)
        # Kind::Table in the source reads "table" in the report; the cell holds the report's name
        out[name] = (int(value), kind.lower(), cli or "")
    return out


def expected_kinds():
    """the reads name each lever cell pin must carry: a ValuePin threshold is a
    threshold, a prefill/value parse is `parse`, a plain pin is a table row."""
    kinds = {}
    for name, pin in tld.PINS.items():
        if name == "GGML_OPENCL_CONCAT_SMALL_MAX":
            kinds[name] = "threshold"
        elif isinstance(pin, (tld.PrefillPin, tld.ValuePin)):
            kinds[name] = "parse"
        else:
            kinds[name] = "table"
    return kinds


def setting_text(value, kind):
    """the report's setting column: on, off, or the number the lever resolves."""
    if kind == "threshold":
        return str(value)
    if value == 0:
        return "off"
    if value == 1:
        return "on"
    return str(value)


REPORT_LINE_RE = re.compile(r"^  (\S+)\s+(\S+)\s+(\S+)\s+(default|env|cli)(?:\s+(.*))?$")


def report_lines(out):
    """the binary's report lines as name -> (setting, reads, source, rest).

    The rest is the environment's raw text when the source is `env` (the text
    the engine's door reads, as it is), empty otherwise.
    """
    lines = {}
    for line in out.split("\n"):
        m = REPORT_LINE_RE.match(line)
        if m is None or m.group(3) not in READS:
            continue
        lines[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5) or "")
    return lines


class Registry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = registry_rows()

    def test_registry_carries_every_lever_cell_pin(self):
        # the report's default state is the audited default: every pin of the
        # lever cell is in the registry at its value, and nothing else is
        kinds = expected_kinds()
        for name, pin in sorted(tld.PINS.items()):
            self.assertIn(name, self.rows,
                          "%s ships %d but the report does not name it: the default-on set is incomplete"
                          % (name, pin.value))
            if name not in self.rows:
                continue
            value, kind, cli = self.rows[name]
            self.assertEqual(value, pin.value,
                             "%s: the registry carries %d, the lever cell pins %d (%s)"
                             % (name, value, pin.value, pin.source))
            self.assertEqual(kind, kinds[name], "%s: the registry reads it as %r" % (name, kind))
            self.assertEqual(cli, "", "%s: the registry names a CLI door the decision has not delivered" % name)
        self.assertEqual(set(self.rows), set(tld.PINS) | set(ARCINT_PINS),
                         "the registry and the pins disagree on the tracked set")

    def test_every_default_on_lever_is_in_the_registry(self):
        # the check mode exists for the default-on levers: every pin that ships
        # on is reported, at its on value
        for name, pin in sorted(tld.PINS.items()):
            if pin.value == 0:
                continue
            self.assertIn(name, self.rows, "%s ships on and the report does not name it" % name)
            self.assertEqual(self.rows[name][0], pin.value)
        for name, (_path, _stmt, want) in ARCINT_PINS.items():
            self.assertIn(name, self.rows)
            self.assertEqual(self.rows[name][0], want, "%s: the registry does not carry its default-on value" % name)

    def test_the_arcint_knobs_ship_their_parsed_defaults(self):
        # the registry's ARCINT half, at the parse that decides it: the statement
        # is present and the value an unset variable must resolve is the registry's
        for name, (path, statement, want) in sorted(ARCINT_PINS.items()):
            self.assertTrue(path.is_file(), "%s is missing" % path)
            text = path.read_text()
            self.assertIn(norm(statement), norm(text),
                          "%s: the parse this pin reads moved: %r" % (name, statement))
            value, kind, _cli = self.rows.get(name, (None, None, None))
            self.assertEqual(value, want, "%s: the registry carries %r" % (name, value))
            self.assertEqual(kind, "arcint")
        # the DFlash feature-dev default is the in-file macro the parse names
        self.assertIn("#define ARCINT_DFLASH_FEAT_DEV_DEFAULT 1", DFLASH.read_text(),
                      "ARCINT_DFLASH_FEAT_DEV's default macro is not 1 any more")

    def test_no_cli_door_and_no_writing(self):
        # read-only: no tracked lever carries a CLI flag today, and the report
        # module writes no environment (a report that could set a lever is not a report)
        for name, (_value, _kind, cli) in sorted(self.rows.items()):
            self.assertEqual(cli, "", "%s names a CLI door today" % name)
        text = REGISTRY_SRC.read_text()
        for writing in ("setenv", "putenv", "unsetenv"):
            self.assertNotIn(writing, text, "the report module calls %s: it is not read-only" % writing)


class Wiring(unittest.TestCase):
    def test_the_flag_and_the_variable_are_wired(self):
        config = CONFIG.read_text()
        self.assertIn('"--check-levers"', config, "--check-levers does not parse")
        self.assertIn("cfg.check_levers = true;", config)
        self.assertIn("--check-levers", config, "the usage text does not name the flag")
        self.assertIn("check_levers", CONFIG_H.read_text())
        main = MAIN.read_text()
        self.assertIn("cfg.check_levers", main, "main does not answer --check-levers")
        self.assertIn("report_text()", main)
        self.assertIn("ARCINT_CHECK_LEVERS", main, "main does not read ARCINT_CHECK_LEVERS")
        self.assertIn("report_lines()", main, "the boot report is not logged")
        # the report exits before any load: the flag's branch stands with --version's,
        # before the backend is constructed
        self.assertLess(main.index("cfg.check_levers"), main.index("make_llama_backend"),
                        "--check-levers must answer before the engine loads")
        self.assertIn("ARCINT_CHECK_LEVERS", SWITCHES.read_text(),
                      "docs/switches.md has no row for ARCINT_CHECK_LEVERS")


class BinaryReport(unittest.TestCase):
    """the built binary's --check-levers output, when the caller hands it one."""

    @classmethod
    def setUpClass(cls):
        if ARCINT_BINARY is not None and not Path(ARCINT_BINARY).is_file():
            raise AssertionError("--arcint names no file: %s" % ARCINT_BINARY)

    def setUp(self):
        if ARCINT_BINARY is None:
            self.skipTest("no --arcint binary given")

    def run_report(self, overrides=None):
        names = set(self.rows_names()) | {"ARCINT_CHECK_LEVERS"}
        env = {k: v for k, v in os.environ.items() if k not in names}
        env.update(overrides or {})
        proc = subprocess.run([ARCINT_BINARY, "--check-levers"], env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, "arcint --check-levers exited %d:\n%s" % (proc.returncode, proc.stderr))
        return report_lines(proc.stdout)

    def rows_names(self):
        return registry_rows().keys()

    def test_the_default_report_is_the_shipped_defaults(self):
        rows = registry_rows()
        lines = self.run_report()
        self.assertEqual(set(lines), set(rows), "the binary's report and the registry disagree on the set")
        for name, (value, kind, _cli) in sorted(rows.items()):
            setting, reads, source, _rest = lines[name]
            self.assertEqual(setting, setting_text(value, kind), "%s: the report says %r" % (name, setting))
            self.assertEqual(reads, kind)
            self.assertEqual(source, "default", "%s: the report names %r with the variables unset" % (name, source))

    def test_an_environment_value_reports_its_door_and_text(self):
        lines = self.run_report({"GGML_OPENCL_TOPK_NIB": "0", "ARCINT_GREEDY_DEVICE": "0",
                                 "GGML_OPENCL_CVT_FUSE": "3"})
        self.assertEqual(lines["GGML_OPENCL_TOPK_NIB"], ("off", "table", "env", "0"))
        self.assertEqual(lines["ARCINT_GREEDY_DEVICE"], ("off", "arcint", "env", "0"))
        self.assertEqual(lines["GGML_OPENCL_CVT_FUSE"], ("3", "parse", "env", "3"))
        # the rest keeps its shipped default
        self.assertEqual(lines["GGML_OPENCL_TOPK_SCAN"][2], "default")
        self.assertEqual(lines["ARCINT_LOGITS_INPLACE"][2], "default")


if __name__ == "__main__":
    unittest.main()