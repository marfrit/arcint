#!/usr/bin/env python3
"""Who wrote a patch, checked instead of assumed.

Two rules, both about the message header of a patch in contrib/llama.cpp/patches:

  1. forward-looking: a patch that is not in the frozen baseline must carry a Co-Authored-By
     trailer. The baseline (contrib/llama.cpp/patch-attribution-baseline.txt) is the list of
     patches that existed when this lint landed without one; their attribution is unknown and
     stays unknown - nobody can recover what was not recorded, and a guessed trailer is worse
     than a missing one. So the list is frozen, not fixed up, and only patches added later are
     held to the rule.
  2. always, baseline or not: a trailer whose address names a vendor that its model name does
     not is a contradiction (a DeepSeek model with an @anthropic.com address says one of the two
     is copied from somewhere else). Neutral addresses (example.invalid, a local domain, no
     address at all) are not a contradiction and are not reported: they name no vendor.

Usage:
    tools/patch_attribution_lint.py                 check the tree, exit 1 on a finding
    tools/patch_attribution_lint.py --report        also print the attribution-unknown list
    tools/patch_attribution_lint.py --patches D --baseline F     another tree

Nothing here names a model, a host or a session: the vendor words are what a trailer's own text
carries, and the check only compares them with each other.
"""
import argparse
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

# an address domain that names a vendor: the model it is paired with must be that vendor's
DOMAIN_VENDORS = (
    (".anthropic.com", "anthropic"),
    ("anthropic.com", "anthropic"),
    (".deepseek.com", "deepseek"),
    ("deepseek.com", "deepseek"),
    (".openai.com", "openai"),
    ("openai.com", "openai"),
    (".alibaba-inc.com", "qwen"),
    ("alibaba-inc.com", "qwen"),
)

TRAILER_RE = re.compile(r"^Co-Authored-By:\s*(.+?)\s*$")
EMAIL_RE = re.compile(r"<([^<>@\s]+)@([^<>\s]+)>")


def message_header(text):
    """the part of a patch file that is its commit message (before the first diff)."""
    idx = text.find("\ndiff --git ")
    return text if idx < 0 else text[:idx]


def trailers(header):
    """[(name, address_or_None)] of a message header's Co-Authored-By lines."""
    out = []
    for line in header.split("\n"):
        m = TRAILER_RE.match(line)
        if m is None:
            continue
        who = m.group(1)
        e = EMAIL_RE.search(who)
        name = who[:e.start()].strip() if e else who.strip()
        out.append((name, e.group(0) if e else None))
    return out


def vendors_in(name):
    low = name.lower()
    return {vendor for vendor, words in NAME_VENDORS if any(w in low for w in words)}


def vendor_of_domain(address):
    if address is None:
        return None
    e = EMAIL_RE.search(address)
    if e is None:
        return None
    domain = e.group(2).lower()
    for suffix, vendor in DOMAIN_VENDORS:
        if domain == suffix.lstrip(".") or domain.endswith(suffix):
            return vendor
    return None


def load_baseline(path):
    if not path.exists():
        return None
    names = set()
    for line in path.read_text().split("\n"):
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(line)
    return names


def check(patches_dir, baseline_path):
    """(errors, unknown, stale) - the findings, the unattributed list, baseline entries gone."""
    baseline = load_baseline(baseline_path)
    errors = []
    unknown = []
    seen = set()
    for path in sorted(patches_dir.glob("*.patch")):
        header = message_header(path.read_text(errors="replace"))
        found = trailers(header)
        seen.add(path.name)
        if not found:
            unknown.append(path.name)
            if baseline is not None and path.name not in baseline:
                errors.append("%s: no Co-Authored-By trailer (added after the lint's baseline)"
                              % path.name)
        for name, address in found:
            vendor = vendor_of_domain(address)
            if vendor is not None and vendor not in vendors_in(name):
                errors.append("%s: %r carries %s, which names %s - the model name does not"
                              % (path.name, name, address, vendor))
    stale = sorted(baseline - seen) if baseline is not None else []
    return errors, unknown, stale


def main(argv):
    here = pathlib.Path(__file__).resolve()
    root = here.parent.parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(root), help="the arcint tree (default: this script's)")
    ap.add_argument("--patches", default=None, help="the patch directory")
    ap.add_argument("--baseline", default=None, help="the frozen unattributed list")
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
        print("patch-attribution: the baseline %s is missing (it is the frozen list of patches "
              "whose attribution is unknown; every patch would have to carry a trailer without "
              "it)" % baseline, file=sys.stderr)
        return 2

    errors, unknown, stale = check(patches, baseline)
    if args.report:
        print("attribution unknown (%d patches, frozen in %s):" % (len(unknown), baseline.name))
        for name in unknown:
            print("  %s" % name)
    for name in stale:
        print("patch-attribution: %s is in the baseline and no longer in the series" % name)
    for err in errors:
        print("patch-attribution: %s" % err)
    n_patches = len(list(patches.glob("*.patch")))
    print("patch-attribution: %d patches, %d with a trailer, %d attribution unknown (frozen), "
          "%d finding(s)" % (n_patches, n_patches - len(unknown), len(unknown), len(errors)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))