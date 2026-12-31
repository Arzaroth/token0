# DEC-20261230-e3ff45 Flat binary through the a.out kludge

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-29

**What** Build one NASM binary with a Multiboot entry.

**Why** Multiboot 1 with bit 16 set gives the loader the load and BSS addresses in the header, so NASM emits one flat binary with `org 0x100000` and no linker step. QEMU refuses 64-bit ELF kernels on `-kernel`; the kludge avoids the ELF64 to ELF32 dance.

**Where** `kernel/token0.asm` `kernel/boot.asm` `kernel/main.asm` `kernel/bss.asm`

**Tests** `host/kernel_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
