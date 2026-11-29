# TODO

Deferred work, queued behind feature development.
Feature backlog with design notes lives in [ROADMAP.md](ROADMAP.md).

## Decisions before M1

- **Format version field and alignment**: 64-byte alignment is enough for
  AVX2 loads; 4 KiB alignment would let tensors be mapped separately later.
  Pick one before the first `.t0` file is written.

## Decisions before M4

- **MADT or broadcast**: broadcast INIT-SIPI-SIPI is simpler and works under
  QEMU and on most boards; parsing the ACPI MADT gives the exact core list.
  Start with broadcast, revisit on real hardware.

## Development

- **Kernel coverage**: the 98% floor measures the host tools only. Measure
  the kernel too, by running the boot tests under TCG with a QEMU plugin that
  logs executed addresses and mapping them to lines through a NASM listing.
