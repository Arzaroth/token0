# DEC-20261231-0b91ca Blood tests

**Kind** ADR

**Status** active

**Who** The maintainer requested a native suite with independent fixtures.

**When** 2026-12-31

**What** Run tests in Blood. Generate expected results separately with NumPy and Hugging Face and commit them as text.

**Why** A fresh build can test the host and kernel without installing a Python environment. Independent expected values catch errors even if both implementations agree.

**Where** `scripts/test.sh` `scripts/coverage.sh` `mise.toml` `.repo/test` `.repo/lint` `.github/workflows/ci.yml` `tests/oracle/generate.py` `tests/golden/*.tsv` `pyproject.toml` `uv.lock`

**Tests** `host/*_tests.blood` compare hashes, trace bits, IDs, chat bytes and boot behavior.

**Evidence** Native and Haswell builds produced the same short-context model hash. Regenerating the tiny vectors reproduced the committed bytes.

**Revisit** Recheck the vectors on changes to the seed, checkpoint format, tokenizer, arithmetic or toolchain.

**Alternatives** Running the oracle in the suite would require Python on every runner. Testing only the two implementations could hide shared defects.

**Consequences** Review fixture changes independently of the code that consumes them. Keep the 98% coverage requirement on the host. The offline generator and kernel are outside the kcov report.
