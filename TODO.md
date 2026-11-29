# TODO

Deferred work, queued behind feature development.
Feature backlog with design notes lives in [ROADMAP.md](ROADMAP.md).

## Decisions before M4

- **MADT or broadcast**: broadcast INIT-SIPI-SIPI is simpler and works under
  QEMU and on most boards; parsing the ACPI MADT gives the exact core list.
  Start with broadcast, revisit on real hardware.

## Development

- **Kernel coverage**: the 98% floor measures the host tools only. Measure
  the kernel too, by running the boot tests under TCG with a QEMU plugin that
  logs executed addresses and mapping them to lines through a NASM listing.
