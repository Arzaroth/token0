#!/usr/bin/env bash
# A bootable hybrid BIOS + UEFI ISO: GRUB, the kernel, and a model as its
# Multiboot module. Boot it from a USB stick, a CD, or QEMU's -cdrom.
#
#   scripts/iso.sh MODEL.t0 [-o build/token0.iso] [-- KERNEL OPTIONS...]
#
# Needs grub-mkrescue with the i386-pc and x86_64-efi platforms, xorriso and
# mformat (Arch: grub libisoburn mtools; Debian: grub-pc-bin
# grub-efi-amd64-bin xorriso mtools).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
KERNEL="${TOKEN0_KERNEL:-$REPO_DIR/build/token0.bin}"
OUT="$REPO_DIR/build/token0.iso"
MODEL=""
OPTIONS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
  -o) OUT="$2"; shift ;;
  --) shift; OPTIONS=("$@"); break ;;
  -h | --help)
    sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
    exit 0
    ;;
  *)
    if [[ -n "$MODEL" ]]; then
      echo "iso: one model only (got $MODEL and $1)" >&2
      exit 1
    fi
    MODEL="$1"
    ;;
  esac
  shift
done

if [[ -z "$MODEL" ]]; then
  echo "iso: which model? scripts/iso.sh MODEL.t0" >&2
  exit 1
fi
for f in "$KERNEL" "$MODEL"; do
  if [[ ! -f "$f" ]]; then
    echo "iso: $f is missing" >&2
    exit 1
  fi
done
for tool in grub-mkrescue xorriso mformat; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "iso: $tool not found (see scripts/iso.sh --help)" >&2
    exit 1
  fi
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/boot/grub"
cp "$KERNEL" "$STAGE/boot/token0.bin"
cp "$MODEL" "$STAGE/boot/model.t0"
cat >"$STAGE/boot/grub/grub.cfg" <<CFG
set timeout=0
serial --unit=0 --speed=115200
terminal_input serial console
terminal_output serial console
menuentry "token0" {
    if [ "\$grub_platform" = efi ]; then
        insmod efi_gop
    fi
    multiboot2 /boot/token0.bin ${OPTIONS[*]}
    module2 /boot/model.t0
    if [ "\$grub_platform" != efi ]; then
        set gfxpayload=text
    fi
    boot
}
CFG
mkdir -p "$(dirname "$OUT")"
grub-mkrescue -o "$OUT" "$STAGE" 2>&1 | grep -v '^xorriso : \(UPDATE\|NOTE\)' >&2 || true
if [[ ! -s "$OUT" ]]; then
  echo "iso: grub-mkrescue failed" >&2
  exit 1
fi
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
