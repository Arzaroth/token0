# DEC-20261230-68f8d3 A framebuffer console from GRUB, not a UEFI loader

**Kind** Rule

**Status** active

**Who** unknown

**When** 2026-11-30

**What** Use the framebuffer GRUB provides when available.

**Why** UEFI machines have no VGA text mode, so the screen there is the GOP framebuffer. GRUB already boots the ISO under UEFI and passes the framebuffer through Multiboot, so the kernel only draws text into it: no PE/COFF image, no boot services, the same Multiboot entry everywhere. The ISO's `grub.cfg` asks for text under BIOS, so BIOS boots keep VGA text. The font is token0's own, drawn as `0b` rows in `kernel/font.asm`: no third-party font, no generator, nothing outside the NASM source tree. The framebuffer is mapped write-combining through the PAT, since firmware MTRRs usually leave it uncached and redrawing the screen on every scrolled line would crawl.

**Where** `kernel/framebuffer.asm` `kernel/console.asm` `kernel/font.asm` `kernel/keyboard.asm` `kernel/serial.asm`

**Tests** `host/iso_tests.blood` `host/chat_tests.blood` checks the affected contract.

**Evidence** Historical decision recorded under this title in commit 3e339e0. The original decision maker was not recorded.

**Revisit** Reassess when the constraints behind this choice change.
