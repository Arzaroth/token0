# DEC-20261230-15f383 Pre-tokenisation in the kernel

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-29

**What** Split the input into pieces before applying merges.

**Why** Encoding the whole message as one BPE sequence drifts from the real tokenizer on punctuation and digits. token0 approximates Qwen2's pre-tokenisation regex over byte classes so prompts tokenise as Hugging Face does for ASCII text.

**Where** `kernel/tokenizer.asm` `tests/oracle/token0/bpe.py`

**Tests** `host/model_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
