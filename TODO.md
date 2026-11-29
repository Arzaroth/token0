# TODO

Deferred work, queued behind feature development.
Feature backlog with design notes lives in [ROADMAP.md](ROADMAP.md).

## From the M2-M4 review

- **NaN and Inf parity**: `vmaxps`/`vminps`, `vmaxss` and `argmax` treat NaN
  differently from numpy, and `vcvtps2dq` turns Inf into -128. Only matters
  for a broken model, but the reference could mirror the kernel.
- **RAM above the PCI hole**: the heap uses only the available region that
  holds its start, so on q35 with more than 2.75 GiB (or anything above
  4 GiB) a bigger context or model panics with `out of memory`.
- **A fault on an AP**: the BSP waits for its done flag forever, and the
  exception text can interleave with the BSP's output. Give dispatch a
  timeout and the console a lock.
- **MADT**: broadcast INIT is still the only way cores are found; revisit
  on real hardware.

## Development

- **Kernel coverage**: the 98% floor measures the host tools only. Measure
  the kernel too, by running the boot tests under TCG with a QEMU plugin that
  logs executed addresses and mapping them to lines through a NASM listing.
