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
- **MADT**: broadcast INIT is still the only way cores are found (the MADT
  only gives the count to wait for); revisit on real hardware. Under UEFI
  there is no RSDP in low memory, so the count falls back to CPUID's
  quiet-spell rule, which can lose cores whose vCPU starts late on a busy
  host; Multiboot 2 would hand over the RSDP.
- **Console cost at boot**: each character is about seven exits to QEMU
  (LSR poll, THR write, VGA cell, four CRTC writes for the cursor), most of
  the remaining in-kernel boot time; moving the cursor once per string or
  line, and filling the 16550 FIFO after one LSR check, would cut it.

## Development

- **Flaky keyboard test**: `test_keyboard_works_without_a_serial_port`
  fails about one run in five on a heavily loaded host (load 25-40): the
  `/halt` typed as PS/2 keys every 0.5 s never lands within its 60 s.
  Find whether keys are dropped (QEMU's PS/2 queue) or the chat eats them.

- **Kernel coverage**: the 98% floor measures the host tools only. Measure
  the kernel too, by running the boot tests under TCG with a QEMU plugin that
  logs executed addresses and mapping them to lines through a NASM listing.
