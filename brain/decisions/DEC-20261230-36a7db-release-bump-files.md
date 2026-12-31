# DEC-20261230-36a7db Track release versions

**Kind** Rule

**Status** active

**Who** The maintainer requested the shared baseline. The implementing agent chose the local integration.

**When** 2026-12-30

**What** Keep the version in the manifest and lock file synchronized.

**Why** The kernel banner, host version and release tag must identify the same build.

**Where** `pyproject.toml` `uv.lock` `host/main.blood`

**Tests** `host/harness_tests.blood` checks the affected contract.

**Evidence** Repository setup and maintenance instructions for token0.

**Revisit** Reassess when the constraints behind this choice change.
