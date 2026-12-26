# arcint — session rules

Source of truth: README.md (scope), DESIGN.md (architecture, invariants,
the current measured state), llm.txt (machine summary); the dated record
behind DESIGN.md — the campaign documents, design notes, milestone and
window records — was kept on the `qfndev` branch, retired at 2.0.0, and is
archived at the git tag `qfndev-history` (`docs/history.md`); the living
record is `CHANGELOG.md`, `DESIGN.md`, `docs/` and the commit messages.
Read DESIGN.md before touching anything; the invariants in §3.4/§3.8 and
the gates in §5 are not negotiable.

## RTFM MANDATE — first, every turn

`AGENTS.md` carries this mandate in full and binds OpenCode and Pi; it binds
Claude Code identically. Before the first substantive tool call of any turn
that touches a design decision, a mechanism, a milestone or a campaign:

1. Read the record that covers the work. For a campaign-era defect or
   lever: `docs/campaigns/README.md` at the tag `qfndev-history`, and the
   campaign document covering the work. Each is written to be sufficient on
   its own. (`qfndev`, the commit collector that carried them, was retired
   at 2.0.0; `git show qfndev-history:<path>` reads the archived record from
   any checkout — `git fetch origin tag qfndev-history` first if the tag is
   not local. AGENTS.md says how; its mandate section is what the session
   hook injects every turn.) For the current tree state: `DESIGN.md` and the
   `CHANGELOG.md` entry the tree stands at.
2. Check the archived `docs/campaigns/research-*.md` — the prior art may
   already be surveyed.
3. If the task cites an external project, read its SOURCE, not only its
   paper (`~/src/Strata-ref`, `~/src/FreeToken-ref`, `~/src/ninfer` are checked out). Where
   paper and code disagree, the code wins.
4. State the EVIDENCE CLASS of every disposition you write — `paper`,
   `code`, or `measured-here`. A row without one is not a disposition.
5. A label is not evidence. `CONFIRMED`/`DEVIATION`/`UNSUPPORTED` records
   what someone concluded from the evidence they had; check what that was.
6. A negative that was never tried is not verified.
7. Touching a GPU? `docs/sop-card-window.md` first — sampler before the
   leg, card identity by PCI id (DRM numbering is INVERTED vs arcint's GPU.N),
   zombie sweep by pid.

The cost of ignoring this is on the record in `AGENTS.md` and in
`docs/research-freetoken-code.md` (at tag `qfndev-history`): a 0.5.1 serving route measured at 7.06x
the device residency per layer and 623x the warm forward, whose root cause
sat in `docs/campaigns/` for ten days before it was built.

## This repository is public

Every commit lands where anyone can read it. That is an authoring rule, not a
release step:

- No host names, no addresses, no credentials — not in code comments, not in
  DESIGN.md, not in a commit message. "the dev host", "GPU.0", "the 24 GB card".
  Until 0.2.3 a separate tree was sanitised on every release; that step is gone,
  and with it the safety net that used to catch this.
- Anything operator-local — which machine, which unit manager, how to reach it —
  belongs in `CLAUDE.local.md`, which is git-ignored and read alongside this
  file. If you need infrastructure detail that is not there, ask rather than
  writing it down here.
- Uncommitted work is invisible and cannot be published on purpose or by
  accident. Commit before a release; a dirty tree at release time is how someone
  else's work-in-progress nearly went out once.

## Measurement discipline

- Quality gate: the acceptance task (a Lua CSV parser to RFC 4180, scored by
  executing the candidate code) at 10/10 for the coder artifact is the bar.
  Equivalence — cold against warm cache, one lane against two, paged against
  stateful, MTP on against off — must be byte-exact.
- A test must be able to fail. Run the red case first; a check that was green
  before the change measures nothing.
- Measure at the endpoint that matters, and name the card, the depth, the KV
  precision and the configuration whenever a number moves. Every correction in
  this repository's history came from one of those being implied instead of
  stated.
- A claimed defect or explanation is accepted only with a measurement of its
  root cause. A mechanism that is narrated and not measured gets retracted on
  the record rather than edited away — see DESIGN §7.0.1.
- Profiles taken at a past-0 chunk overstate every node share: chunk k attends
  to everything before it, so the first chunk is the cheapest in any run. Two
  retracted headlines came from exactly that.
- Report what actually happened, including the parts that did not work.

## Model selection for agents / subagents

* Daily coding and implementation: Sonnet 5 for feature work, routine
  debugging, and most subagent execution.
* Complex architecture: Opus 5 for thorough code reviews, subtle bug detection
  and architectural trade-offs — high-value, low-volume work that benefits from
  deeper reasoning.
* Simple subagent tasks: Haiku 4.5 for bounded searches, summaries or
  mechanical file operations, to keep latency and cost down.
* Hardest agentic work: Fable 5 for code reviews before pushing.

## Language

Code and docs in English. Conversation follows the user.
