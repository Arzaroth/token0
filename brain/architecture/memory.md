# Memory

`mem_init` (`kernel/memory.asm`) runs once after the CPU check.

- **Module 0** (Multiboot flag bit 3): its start and end become
  `module_base` and `module_size`. The model is used where the loader put it,
  never copied.
- **Heap**: starts at the end of the BSS or of the module, whichever is
  higher, rounded up to 2 MiB. It ends where the Multiboot memory map's
  available region containing that start ends (flag bit 6), or at
  `1 MiB + mem_upper` without a map, and never past the 64 GiB identity map.
- **alloc(size)**: 64-byte aligned bump allocation, never freed. Memory is
  not zeroed (QEMU and firmware hand it over zeroed, and nothing reads a
  buffer before writing it).
- **panic(message)**: prints `panic: <message>` and writes `0x7E` to the
  debug-exit port, so QEMU exits with 253; on hardware the core halts.

Budget for Qwen3-0.6B: 616 MiB of weights plus 448 MiB of KV cache at 2048
positions, so 2 GiB of RAM is comfortable.

## Sources

- `kernel/memory.asm`, `kernel/model.asm`
