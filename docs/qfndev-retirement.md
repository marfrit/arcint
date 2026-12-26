# `qfndev` retirement audit (TQ #465, arcint 2.0.0)

Date: 2026-12-26. The commit collector `qfndev` is retired for the 2.0.0
release. The branch model is two branches: `main` is released code,
`development` holds finished card-proven features (`CONTRIBUTING.md`). This
document is the audit trail: what was found, what changed, and what the
operator still has to do. Evidence classes: `code` = read in this tree,
`measured-here` = checked against the live git state on 2026-12-26.

## 1. The archive tag (measured-here)

- `origin/qfndev` tip at retirement-prep time: **`d71c7ba1`** ("Merge
  development (1.9.5-1.9.7, condensed README/MISSION, Batch A) into qfndev",
  2026-12-25), fetched 2026-12-26.
- Annotated tag **`qfndev-history`** (tag object `8090fefc`, tagger 2026-12-26)
  points at `d71c7ba1`. It exists **locally only** — `git ls-remote origin
  refs/tags/qfndev-history` is empty. Precedent: `openvino-history`
  (`docs/history.md`).
- The tag message carries the same instructions as this document: push it
  before deleting the branch, or re-tag if `qfndev` moves first.

## 2. Citation convention (code)

Every citation of an archived document in this tree now reads
**"(on tag `qfndev-history`)"** and names the file at that tag:

    git fetch origin tag qfndev-history
    git show qfndev-history:docs/campaigns/README.md
    git ls-tree --name-only qfndev-history docs/campaigns/

`AGENTS.md`'s RTFM mandate block was rewritten around the tag (it previously
instructed readers to fetch and read `origin/qfndev`). The mandate's rules
are unchanged — read the campaign index first, check the research surveys,
read cited projects' source, state evidence classes, labels are not
evidence, negatives require an attempt, SOP before any card leg, answer-level
correctness — only the pointer moved from a branch to a tag.

## 3. Files changed (code)

`git grep -n qfndev` across the repo (excluding the vendored patch files,
which carry upstream text and are out of `test_markers.cpp`'s scope by
design) found 13 files. All mentions are now retirement-context:

| file | change |
|---|---|
| `AGENTS.md` | mandate block: `origin/qfndev` → tag `qfndev-history`; two-branch model stated |
| `CLAUDE.md` | RTFM summary + research citation pointer → tag |
| `CONTRIBUTING.md` | branch-model section: collector retired, archive at tag |
| `DESIGN.md` | 7 campaign citations "(on the `qfndev` branch)" → "(on tag `qfndev-history`)" |
| `docs/history.md` | new "Retired branches" entry: `qfndev` → `qfndev-history` @ `d71c7ba1` |
| `docs/design-pruefstand-cell.md`, `docs/research-freetoken.md` | header note: linked docs "lived on" `qfndev`, now archived at the tag |
| `contrib/refkernels/trellis-fa/binding-notes.md` | 2 campaign citations → tag |
| `src/api/responses.{cpp,h}`, `src/api/responses_state.cpp`, `src/api/responses_stream.cpp`, `tests/test_responses_outids.cpp` | comment-only: `feyntalk.md` citations → tag (no code change; `test_responses_outids.cpp` is a comment edit) |

`contrib/llama.cpp/README.md` also picked up the series sync this release
needs (verified by counting `patches/`: 434 patches total, 12 base + 422
incremental `0097`–`0619`, 25 in `0590`–`0619`): the count, the incremental
range header, and the `0590`–`0619` row (0616 FV51, 0617 `inkling2_loop`
loader, 0618 nanbeige, 0619 rect-GDN Intel kernels + sin/cos unary).

Not touched, by design:

- `CHANGELOG.md` — released history stays as it shipped (it contains no
  `qfndev` mention anyway; `test_markers.cpp` excludes it explicitly).
- `contrib/llama.cpp/patches/*` — upstream text, out of scope.
- Tests that assert on text: `git grep -n qfndev -- tests/` finds one hit,
  the comment in `test_responses_outids.cpp` updated above. No test asserts
  on the string `qfndev` itself.

## 4. Operator steps (not done by this TQ)

1. **Push the tag**: `git push origin qfndev-history` — before the branch is
   deleted, and after re-checking the tip (`git fetch origin qfndev &&
   git rev-parse origin/qfndev`; if it moved past `d71c7ba1`, re-tag).
2. **Delete the branch** once the tag is on origin and the 2.0.0 release is
   cut: `git push origin --delete qfndev` (operator's call; the tag is the
   only copy of `docs/campaigns/` afterwards).
3. Fleet agents pick the new `AGENTS.md` up from `development`/`main` when
   this lands; until then their mandate still names the branch (the branch
   still exists, so nothing breaks in the interim).

## 5. Verification (measured-here)

- `python3 tools/patch_attribution_lint.py` — 0 findings (patches untouched).
- `python3 -m unittest tests/python/test_patch_series_order.py
  tests/python/test_patch_attribution_lint.py` — green.
- `tests/test_markers.cpp` scan (chat-template markers in docs/src/tests):
  emulated over the changed files — no marker literals introduced.
- Comment-only C++ edits: no behavior change; the unit ladder
  (`arcint-test`) is unaffected by construction.