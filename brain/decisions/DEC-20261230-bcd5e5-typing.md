# DEC-20261230-bcd5e5 Prefill while the user types

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-12-01

**What** Process complete words while waiting for input.

**Why** Time to first token is what a chat user feels, and the kernel spends most of its life waiting for keys. So the wait does the work: it warms the model's pages, feeds the template's opening, and feeds every pretoken of the line that typing more cannot change. Only the last pretoken and the closing template are left for Enter. It needs no new arithmetic: each fed token is the same `forward` at the same position, so the cache holds the same bits as feeding the whole prompt at Enter, and a backspace is a roll back of `pos`. Warming is reads only and stays off while anything is dispatched, so `prompt=`, `tokens=` and `bench=` never see it.

**Where** `kernel/chat.asm` `kernel/keyboard.asm`

**Tests** `host/chat_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
