---
name: feature-treatment
description: Ship a finished token0 feature branch the full way - rebase onto master, run a max-effort multi-agent code review, fix everything confirmed, update the brain/ knowledge base, pass the gate (QEMU tests at the coverage floor), merge, and cut a release. Use when the user says "feature treatment", "treat this branch", "review and merge this feature", or names a worktree/branch to ship.
---

# Feature treatment

The pipeline a finished feature branch goes through before it lands: **rebase ->
max review -> fix -> update brain -> gate -> merge -> release -> clean up**. The
point is that nothing merges without an adversarial review and a green gate.

The branch to treat comes from the argument (a branch or worktree name). If none
given, find it: `wt list` - the feature branch is the non-`master` one, its
worktree under `~/repos/token0.worktrees/<branch>`. Confirm which one if
ambiguous.

## 1. Rebase onto master

```bash
cd ~/repos/token0.worktrees/<branch>
git rebase master
```
Resolve conflicts if any. The branch must sit directly on top of `master` so the
review and the merge see only this feature's diff. Check its layers still read
one at a time (mechanical, then behaviour, then tests and docs), that each layer
builds and passes the gate on its own, and that the branch stays under 149
files: `git diff --name-only master..HEAD | wc -l`.

## 2. Max-effort review (parallel finders)

Get the review diff: `git diff master...HEAD`.

Spawn **independent finder subagents in parallel** (one Agent tool call with
several invocations), each over the same diff with a different lens. Scale the
count to the feature (4-5 is typical):

- **Correctness** - line-by-line; wrong register or operand width, a clobbered
  callee-saved register (`rbx, rbp, r12-r15`) or a helper that no longer
  preserves what `CLAUDE.md` says it does, stack misalignment around a call,
  off-by-one in loops and tails (dimensions that are not a multiple of the
  vector or block width), flags read after an instruction that changed them,
  signed vs unsigned compares and shifts.
- **Numerics and parity** - does the kernel compute exactly what `token0
  reference` computes (quantisation rounding, f16 scale rounding, reduction
  order, exp and sin/cos accuracy, RMSNorm epsilon placement)? Is the result
  still independent of the core count? Would a token move against the
  reference on the real model?
- **Memory and the format** - every offset read from a `.t0` file is checked
  against the format version and the module size; allocations stay inside the
  Multiboot memory map and out of the kernel, the module and MMIO; alignment of
  AVX loads; KV cache bounds at the context limit; the converter and the kernel
  still agree on the layout (`brain/architecture/model-format.md`).
- **Concurrency** - AP start-up and the job barrier: a core reading a job
  before it is published, a done flag shared on one cache line, a missing
  `pause` or fence, the BSP reusing a buffer an AP still reads, per-core
  stacks and scratch that overlap.
- **Host tools and tests** - Python correctness, the tiny-model tests cover
  the new path (and its error paths: bad magic, wrong version, a truncated
  module, a full context), boot tests would fail if the feature broke, and
  coverage of `src/token0` stays at or above 98%.

Each finder returns findings as JSON objects `{file, line, severity, summary,
failure_scenario}`, verified (quote the line), most-severe first. Tell them NOT
to fix anything. Then optionally run one **sweep** finder that has the merged
list and hunts only for gaps.

## 3. Fix what's confirmed

Triage the findings. Fix every **confirmed correctness / numerics / memory /
concurrency** issue and the worthwhile quality ones. For anything
real-but-out-of-scope, add a `TODO.md` line rather than dropping it. Re-verify a
claim before fixing - finders surface plausible-but-wrong items too. Fixes land
as new layers on top:
`[<branch>] fix(<area>): max-review fixes - <one-line summary>`.

## 4. Update the brain

Bring `brain/` in line with what this feature changed - it ships in the SAME
merge, not as a follow-up. Apply the **brain** skill; the essentials:

- New feature -> its `brain/features/*.md`, a row in
  `brain/features/index.md` and the catalog in `brain/BRAIN.md`.
- Changed a subsystem (boot, console, format, inference, tokenizer, SMP) ->
  update its `brain/architecture/*.md`, dropping `(Planned)` when it ships.
- New non-obvious decision -> `brain/decisions.md` with its why. New term ->
  `brain/glossary.md`.
- Tick the shipped items in `ROADMAP.md` and add the `CHANGELOG.md`
  `[Unreleased]` entries if the branch has not already.

Quick check before committing: every relative link in a touched brain doc
resolves to a real file.

## 5. Gate (must be green before merge)

```bash
mise run fmt
mise run check        # ruff, shellcheck, kernel build, tests at the 98% floor
TOKEN0_MODEL=models/qwen3-0.6b.t0 mise run test   # when the branch touches inference
```

## 6. Merge

The repo lives on Forgejo (`origin`), push-mirrored to GitHub where CI runs.
Push the branch, wait for its CI run on the mirror, then fast-forward:

```bash
git push -u origin <branch>
gh run watch -R Arzaroth/token0 "$(gh run list -R Arzaroth/token0 -b <branch> -L 1 --json databaseId --jq '.[0].databaseId')" --exit-status
cd ~/repos/token0
git merge --ff-only <branch>
git push origin master
git push origin --delete <branch>
```

## 7. Release

Run the **release** skill. Pick the bump: **minor** for a new milestone or a
user-visible feature, **patch** for fix-only. Stash any unrelated dirty files
so the tree is clean, then restore them after.

## 8. Clean up

```bash
wt remove <branch>
```

## Done when

The feature is on `master`, the brain reflects the change, the gate was green, a
tag is pushed, and the worktree is gone. Report the version and a one-line
summary of what was fixed in review.
