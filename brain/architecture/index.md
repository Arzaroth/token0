# Architecture

How the pieces fit, from the loader down to the dot product.

| Doc | Covers |
|---|---|
| [boot.md](boot.md) | Multiboot header, long mode, page tables, IDT, SIMD state |
| [console.md](console.md) | COM1, VGA text, PS/2 keyboard, `isa-debug-exit` |
| [model-format.md](model-format.md) | The `.t0` file the converter writes and the kernel reads |
| [inference.md](inference.md) | The arithmetic of a forward pass (kernel side Planned) |
| [tokenizer.md](tokenizer.md) | Pre-tokenisation, BPE, chat template (kernel side Planned) |
| [smp.md](smp.md) | Waking the APs, job barrier, work split (Planned) |
| [testing.md](testing.md) | pytest, QEMU boot tests, tiny model, coverage |

## Sources

- `kernel/`, `src/token0/`
