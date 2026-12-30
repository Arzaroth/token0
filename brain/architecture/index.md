# Architecture

How the pieces fit, from the loader down to the dot product.

| Doc | Covers |
|---|---|
| [boot.md](boot.md) | Multiboot headers and info, long mode, page tables, IDT, SIMD state |
| [console.md](console.md) | COM1, VGA text, framebuffer console, PS/2 keyboard, `isa-debug-exit` |
| [memory.md](memory.md) | Module 0, the memory map, the bump allocator, panics |
| [model-format.md](model-format.md) | The `.t0` file the converter writes and the kernel reads |
| [inference.md](inference.md) | Kernels and the forward pass, in the kernel and the reference |
| [tokenizer.md](tokenizer.md) | Pre-tokenisation, BPE, chat template, in the kernel and on the host |
| [smp.md](smp.md) | Waking the APs, the job barrier, the work split, timing |
| [performance.md](performance.md) | What bounds speed, prefetch, VNNI, the benchmark against llama.cpp |
| [testing.md](testing.md) | pytest, QEMU boot tests, tiny model, coverage |

## Sources

- [kernel/](../../kernel/), [host/](../../host/), [tests/oracle/token0/](../../tests/oracle/token0/)
