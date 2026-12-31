# DEC-20261230-97b1d1 Both Multiboot headers, GRUB on Multiboot2

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-12-03

**What** Support both Multiboot protocols on boot media.

**Why** GRUB under UEFI leaves no RSDP in low memory and Multiboot 1 has no field for it, so the MADT was out of reach and the core count fell back to a timing rule that loses late vCPUs on a busy host. Multiboot2 hands over a copy of the RSDP, so GRUB now boots the kernel with `multiboot2`. QEMU's `-kernel`, which the tests and `token0 run` use, only speaks Multiboot 1, so the kernel keeps that header too and turns Multiboot2 information into the Multiboot1 layout at the top of `kmain`: one reader per field, not two.

**Where** `kernel/multiboot2.asm` `kernel/acpi.asm` `scripts/iso.sh`

**Tests** `host/iso_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
