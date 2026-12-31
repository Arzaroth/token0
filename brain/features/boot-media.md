# Boot media

`mise run iso MODEL.t0 [-- OPTIONS]` (or `scripts/iso.sh MODEL.t0 -o OUT -- OPTIONS`)
writes `build/token0.iso`: a hybrid image that boots from BIOS and UEFI,
from a CD, a USB stick (`dd if=build/token0.iso of=/dev/sdX bs=4M`) or
QEMU's `-cdrom`.

- **Inside**: GRUB (`grub-mkrescue` with the i386-pc and x86_64-efi
  platforms), `/boot/token0.bin`, the model as `/boot/model.t0`, and a
  `grub.cfg` with no menu delay that loads the kernel with `multiboot2`
  (which also hands over the ACPI RSDP, so the MADT gives the core count
  under UEFI too), the model with `module2`, and the OPTIONS as the kernel command line. GRUB's
  own console is on COM1 and the screen. Under UEFI the menu entry loads
  `efi_gop` first; under BIOS it sets `gfxpayload=text` after the
  `multiboot2` line, since that line turns the kernel's framebuffer request
  into `gfxpayload` and a `set` before it is overwritten (a top-level `set`
  does not reach the entry at all).
- **Needs** `grub-mkrescue`, `xorriso` and `mformat` (Arch: `grub`,
  `libisoburn`, `mtools`; Debian and Ubuntu: `grub-pc-bin`,
  `grub-efi-amd64-bin`, `xorriso`, `mtools`).
- **Under BIOS** the kernel gets VGA text mode, as with QEMU's `-kernel`.
- **Under UEFI** there is no VGA text buffer: GRUB picks a GOP mode
  through its `auto` choice (1280x800 under OVMF, as the firmware's own
  mode; `keep` finds no active mode under Multiboot2) and passes it
  as a Multiboot framebuffer, where the kernel draws its own text console
  ([console](../architecture/console.md)). GRUB's `all_video` is not
  loaded: under QEMU its Bochs driver picks an 800x600 mode at 24 bpp,
  which the console does not draw. The Multiboot memory map and the AP
  trampoline at `0x8000` work under OVMF.
- **Size**: the model dominates; Qwen3-0.6B gives an ISO of about 650 MB,
  Qwen3-1.7B about 1.9 GB. Each release carries both as assets.
- **Ventoy**: the ISO boots in Ventoy's normal mode under BIOS and UEFI
  (Ventoy 1.1.18, checked in QEMU with SeaBIOS and OVMF). Ventoy hands over
  to the ISO's GRUB, which reads the model through Ventoy's emulated disk:
  about 80 s for Qwen3-0.6B. Ventoy 1.1 asks for a boot mode first;
  `"VTOY_SECONDARY_BOOT_MENU": "0"` in `ventoy/ventoy.json` skips it.

`host/iso_tests.blood` builds an ISO with the tiny model and boots it under
SeaBIOS and OVMF, checking the tokens against the reference and which screen
the kernel took. A chat ISO booted under OVMF is screendumped through the
QEMU monitor, and its first two text rows are read back by matching each
cell against `kernel/font.asm`. The tests skip where the tools are missing
(CI installs them).

## Sources

- [scripts/iso.sh](../../scripts/iso.sh), [mise.toml](../../mise.toml), [host/iso_tests.blood](../../host/iso_tests.blood)
