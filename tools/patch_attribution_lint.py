#!/usr/bin/env python3
"""Who wrote a patch, checked instead of assumed.

Two rules, both about the message header of a patch in contrib/llama.cpp/patches:

  1. forward-looking: a patch whose series key is not in the frozen baseline must carry a
     Co-Authored-By trailer the grammar below accepts. The baseline
     (contrib/llama.cpp/patch-attribution-baseline.txt) lists the patches that existed when this
     lint landed without one; their attribution is unknown and stays unknown - nobody can recover
     what was not recorded, and a guessed trailer is worse than a missing one. So the list is
     frozen, not fixed up, and only patches added later are held to the rule.
  2. always, baseline or not: a trailer whose address names a vendor that its model name does not
     is a contradiction (a DeepSeek model with an @anthropic.com address says one of the two was
     copied from somewhere else). A contradiction that was recorded in the tree before this lint
     existed is a frozen exception in the baseline file, listed by key, and is reported as such
     instead of being failed: the correction would be a guess, and this lint does not invent
     attribution. Neutral addresses (example.invalid, a local domain, or none at all) name no
     vendor and are not reported.

Keys are the patch's series number (0001, 0000-07) and nothing else: a key carries no commit sha,
so the frozen list is a list of numbers, and a patch keeps its key when its text or its name
changes.

Usage:
    python3 tools/patch_attribution_lint.py              check the tree, exit 1 on a finding
    python3 tools/patch_attribution_lint.py --report     also print the attribution-unknown list
    python3 tools/patch_attribution_lint.py --patches D --baseline F    another tree

Nothing here names a host, a model vendor or a session: the vendor words are the ones a trailer's
own text carries, and the check only compares them with each other. Device-free, stdlib only.
"""
import argparse
import hashlib
import pathlib
import re
import sys

# a trailer's model text -> the vendors it can belong to (lower-case substrings)
NAME_VENDORS = (
    ("anthropic", ("claude", "fable", "opus", "sonnet", "haiku")),
    ("deepseek", ("deepseek", "ds41")),
    ("qwen", ("qwen",)),
    ("openai", ("openai", "gpt-")),
)

# an address domain that names a vendor: the model beside it must be that vendor's. Matched at a
# label boundary (exactly, or after a dot), so a lookalike domain names nobody.
DOMAIN_VENDORS = (
    ("anthropic.com", "anthropic"),
    ("deepseek.com", "deepseek"),
    ("openai.com", "openai"),
    ("alibaba-inc.com", "qwen"),
)

TRAILER_RE = re.compile(r"^Co-Authored-By:\s*(.+?)\s*$")
# the accepted address forms: Name <local@domain> or Name local@domain
ADDRESS_RE = re.compile(r"[<\s]([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})>?")
# the series number, with the letter suffixes the series uses (0129a, 0130b1) and the folded
# 0000-01..0000-12 form: unique across the directory, and free of shas
KEY_RE = re.compile(r"^(\d{4}(?:-\d{2})?[a-z]*\d*)")
# a trailer's name: at least two letters and three characters, and not a placeholder
PLACEHOLDER_NAMES = {"x", "xx", "xxx", "name", "unknown", "none", "n/a", "na", "tbd", "todo", "?", "?"}


def series_key(patch_name):
    """the patch's series number (0001, 0000-07): the key the frozen list uses."""
    m = KEY_RE.match(patch_name)
    return m.group(1) if m else None


def message_header(text):
    """the part of a patch file that is its commit message (before the first diff)."""
    idx = text.find("\ndiff --git ")
    return text if idx < 0 else text[:idx]


def parse_trailer(line):
    """(name, address_or_None, problem_or_None) of one Co-Authored-By line."""
    m = TRAILER_RE.match(line)
    if m is None:
        return None
    who = m.group(1)
    a = ADDRESS_RE.search(" " + who)
    address = "%s@%s" % (a.group(1), a.group(2)) if a else None
    name = (who[: a.start()] if a else who).strip(" <>,").strip() if a else who.strip(" <>,").strip()
    if not name:
        return (who, address, "no name beside the address")
    if name.lower() in PLACEHOLDER_NAMES:
        return (name, address, "a placeholder, not a name")
    if len(name) < 3 or sum(ch.isalpha() for ch in name) < 2:
        return (name, address, "shorter than a name (two letters and three characters at least)")
    return (name, address, None)


def trailers(header):
    """[(name, address, problem)] of a message header's Co-Authored-By lines."""
    out = []
    for line in header.split("\n"):
        if not line.startswith("Co-Authored-By:"):
            continue
        parsed = parse_trailer(line)
        if parsed is not None:
            out.append(parsed)
    return out


def vendors_in(name):
    low = name.lower()
    return {vendor for vendor, words in NAME_VENDORS if any(w in low for w in words)}


def vendor_of_domain(address):
    """the vendor an address domain names, or None. A label boundary only: no lookalikes."""
    if address is None:
        return None
    domain = address.split("@", 1)[-1].lower().rstrip(".")
    for vendor_domain, vendor in DOMAIN_VENDORS:
        if domain == vendor_domain or domain.endswith("." + vendor_domain):
            return vendor
    return None


def load_frozen(path):
    """(unknown keys, exception keys) of the frozen list; None when the file is missing."""
    if not path.exists():
        return None
    unknown, exceptions = set(), set()
    for line in path.read_text().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            if line.startswith("#EXCEPTION"):
                parts = line.split()
                if len(parts) == 2:
                    exceptions.add(parts[1])
            continue
        unknown.add(line)
    return unknown, exceptions


def keys_sha256(keys):
    """the frozen list's identity: the sorted keys, hashed (the test pins this value)."""
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def check(patches_dir, baseline_path):
    """(errors, unknown, stale, exceptions_hit) - findings, unattributed keys, gone keys, hits."""
    frozen = load_frozen(baseline_path)
    errors, unknown, exceptions_hit = [], [], []
    by_key = {}
    for path in sorted(patches_dir.glob("*.patch")):
        key = series_key(path.name)
        if key is None:
            errors.append("%s: no series number, so no key (name a patch like 0571-...)" % path.name)
            continue
        if key in by_key:
            errors.append("%s: the series number %s is used twice (%s)" % (path.name, key, by_key[key]))
        by_key[key] = path.name
        found = trailers(message_header(path.read_text(errors="replace")))
        problems = [p for (_n, _a, p) in found if p]
        for name, _address, problem in found:
            if problem:
                errors.append("%s: the Co-Authored-By line for %r is %s" % (path.name, name, problem))
        if not found:
            unknown.append(key)
            if frozen is not None and key not in frozen[0]:
                errors.append("%s: no Co-Authored-By trailer (its key %s is not in the frozen "
                              "attribution-unknown list)" % (path.name, key))
        for name, address, _problem in found:
            vendor = vendor_of_domain(address)
            if vendor is not None and vendor not in vendors_in(name):
                if frozen is not None and key in frozen[1]:
                    exceptions_hit.append((key, path.name, name, address, vendor))
                else:
                    errors.append("%s: %r carries an address naming %s, which the model name does "
                                  "not - and no frozen exception records it (%s, key %s)"
                                  % (path.name, name, vendor, address, key))
    stale = sorted(frozen[0] - set(by_key)) if frozen is not None else []
    for key in stale:
        errors.append("the frozen list records key %s and the series has no such patch" % key)
    if not by_key:
        errors.append("the patch directory is empty: a series of no patches passes nothing")
    if frozen is not None and len(unknown) != len(frozen[0]):
        errors.append("the series has %d unattributed patches and the frozen list %d entries: an "
                      "entry was added or removed without recording it as a decision"
                      % (len(unknown), len(frozen[0])))
    unused = sorted(frozen[1] - {k for (k, _n, _a, _b, _c) in exceptions_hit}) if frozen is not None else []
    for key in unused:
        errors.append("the frozen exception for key %s no longer applies (the trailer is gone or "
                      "corrected): remove the exception" % key)
    return errors, unknown, stale, exceptions_hit


def main(argv):
    here = pathlib.Path(__file__).resolve()
    root = here.parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(root), help="the arcint tree (default: this script's)")
    ap.add_argument("--patches", default=None, help="the patch directory")
    ap.add_argument("--baseline", default=None, help="the frozen list (attribution unknown)")
    ap.add_argument("--report", action="store_true", help="print the attribution-unknown list")
    args = ap.parse_args(argv[1:])

    base = pathlib.Path(args.root)
    patches = pathlib.Path(args.patches) if args.patches else base / "contrib" / "llama.cpp" / "patches"
    baseline = (pathlib.Path(args.baseline) if args.baseline
                else base / "contrib" / "llama.cpp" / "patch-attribution-baseline.txt")
    if not patches.is_dir():
        print("patch-attribution: no patch directory at %s" % patches, file=sys.stderr)
        return 2
    if not baseline.exists():
        print("patch-attribution: the frozen list %s is missing (it records which patches have no "
              "attribution; without it every patch would have to carry a trailer)" % baseline,
              file=sys.stderr)
        return 2

    errors, unknown, _stale, exceptions_hit = check(patches, baseline)
    if args.report:
        names = {series_key(p.name): p.name for p in sorted(patches.glob("*.patch"))}
        print("attribution unknown (%d patches, frozen by series number in %s):"
              % (len(unknown), baseline.name))
        for key in sorted(unknown):
            print("  %s" % names.get(key, key))
    for key, name, who, address, vendor in exceptions_hit:
        print("patch-attribution: frozen exception - %s (%s) still carries %r with an address "
              "naming %s; recorded, not corrected" % (name, key, who, vendor))
    for err in errors:
        print("patch-attribution: %s" % err)
    n_patches = len(list(patches.glob("*.patch")))
    print("patch-attribution: %d patches, %d with a trailer, %d attribution unknown (frozen), "
          "%d frozen exception(s), %d finding(s)"
          % (n_patches, n_patches - len(unknown), len(unknown), len(exceptions_hit), len(errors)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))