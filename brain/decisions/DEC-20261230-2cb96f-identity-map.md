# DEC-20261230-2cb96f 64 GiB identity map on 2 MiB pages

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-29

**What** Map physical memory directly for kernel and model access.

**Why** Every page is a 2 MiB page: weights are streamed sequentially and 4 KiB pages would cost TLB misses for nothing. 64 GiB covers any machine that would run a small model; the 3 to 4 GiB window is uncached because the local APIC and other MMIO live there.

**Where** `kernel/memory.asm` `kernel/boot.asm`

**Tests** `host/kernel_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
