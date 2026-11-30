# Boot media

`mise run iso MODEL.t0 [-- OPTIONS]` (or `scripts/iso.sh MODEL.t0 -o OUT -- OPTIONS`)
writes `build/token0.iso`: a hybrid image that boots from BIOS and UEFI,
from a CD, a USB stick (`dd if=build/token0.iso of=/dev/sdX bs=4M`) or
QEMU's `-cdrom`.

- **Inside**: GRUB (`grub-mkrescue` with the i386-pc and x86_64-efi
  platforms), `/boot/token0.bin`, the model as `/boot/model.t0`, and a
  `grub.cfg` with no menu delay that loads the kernel with `multiboot`, the
  model with `module`, and the OPTIONS as the kernel command line. GRUB's
  own console is on COM1 and the screen.
- **Needs** `grub-mkrescue`, `xorriso` and `mformat` (Arch: `grub`,
  `libisoburn`, `mtools`; Debian and Ubuntu: `grub-pc-bin`,
  `grub-efi-amd64-bin`, `xorriso`, `mtools`).
- **Under UEFI** there is no VGA text buffer: the chat runs on COM1 only,
  and GRUB prints `no suitable video mode found` before booting, which is
  harmless. The Multiboot memory map and the AP trampoline at `0x8000` work
  under OVMF.
- **Size**: the model dominates; Qwen3-0.6B gives an ISO of about 650 MB,
  Qwen3-1.7B about 1.9 GB. Each release carries both as assets.
- **Ventoy**: the ISO boots in Ventoy's normal mode under BIOS and UEFI
  (Ventoy 1.1.18, checked in QEMU with SeaBIOS and OVMF). Ventoy hands over
  to the ISO's GRUB, which reads the model through Ventoy's emulated disk:
  about 80 s for Qwen3-0.6B. Ventoy 1.1 asks for a boot mode first;
  `"VTOY_SECONDARY_BOOT_MENU": "0"` in `ventoy/ventoy.json` skips it.

`tests/test_iso.py` builds an ISO with the tiny model and boots it under
SeaBIOS and OVMF, checking the tokens against the reference; it skips where
the tools are missing (CI installs them).

## Sources

- `scripts/iso.sh`, `mise.toml`, `tests/test_iso.py`
