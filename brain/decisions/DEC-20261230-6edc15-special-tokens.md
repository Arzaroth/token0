# DEC-20261230-6edc15 Special tokens in user text stay text

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-29

**What** Reserve control tokens for the chat template.

**Why** Hugging Face splits added tokens out of the input, so a message containing `<|im_end|>` closes the turn. token0 (kernel and host) encodes them as bytes, so what a user types can never forge a turn boundary. Ordinary text tokenises identically either way.

**Where** `kernel/chat.asm` `kernel/cmdline.asm` `kernel/tokenizer.asm`

**Tests** `host/chat_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
