# DEC-20261230-aab887 Check the branch before review

**Kind** Rule

**Status** active

**Who** The maintainer requested the shared baseline. The implementing agent chose the local integration.

**When** 2026-12-30

**What** Run stack, documentation, coverage and security checks with the shared baseline and keep review evidence read-only.

**Why** The project needs the same review contracts as the other GitHub tools. Limit CodeRabbit changes to 149 files. Semgrep gives each rule ten seconds per file and warns about incomplete scans so reviewers can inspect the gaps.

**Where** `mise.toml` `.gitignore` `.repo/*` `mise-tasks/*` `.github/workflows/*.yml` `.agents/skills/*` `.claude/skills/*/SKILL.md` `CLAUDE.md` `AGENTS.md`

**Tests** `mise-tasks/gate` checks the affected contract.

**Evidence** Repository setup and maintenance instructions for token0.

**Revisit** Reassess when the constraints behind this choice change.
