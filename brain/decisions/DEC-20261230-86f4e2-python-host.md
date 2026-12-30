# DEC-20261230-86f4e2 Host tools in Python, kernel in assembly

**Kind** Rule

**Status** superseded

**Who** unknown

**When** 2026-11-29

**What** Use Python for host tools and keep the kernel in assembly.

**Why** Converting safetensors, building the merge hash table and computing a reference forward pass are host-side jobs where numpy is the right tool. The kernel itself stays pure NASM. The coverage floor applies to the host tools.

**Where** `tests/oracle/token0/*.py` `pyproject.toml` `uv.lock` `scripts/coverage.sh`

**Tests** `tests/test_cli.py` `tests/test_convert.py` `tests/test_modelfile.py` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
