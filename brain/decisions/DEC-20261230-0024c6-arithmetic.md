# DEC-20261230-0024c6 Exact arithmetic, checked against numpy

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-29

**What** Match the reference operation order exactly on every CPU.

**Why** The kernel will use separate multiply and add rather than FMA, and fixed accumulation orders (eight lanes, four block accumulators), so a numpy reference can repeat it bit for bit and a test can compare tokens and logits exactly instead of within a tolerance. The cost is one extra instruction per block in a memory-bound loop. The reference itself is checked against a float64 forward pass of the original weights (cosine 0.9995 on Qwen3-0.6B).

**Where** `kernel/math.asm` `kernel/forward.asm` `tests/oracle/token0/reference.py` `tests/oracle/token0/quant.py`

**Tests** `host/quant_tests.blood` `host/model_tests.blood` `host/kernel_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
