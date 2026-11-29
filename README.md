# token0

A bare-metal x86-64 operating system, written in assembly, that boots straight
into a language model. Power on, and a few milliseconds later Qwen3-0.6B is
waiting for your first message: no Linux, no libc, no C, no drivers beyond a
serial port, a VGA text screen and a PS/2 keyboard.

> **Status: not usable yet.** The kernel runs Qwen3-0.6B on one core from
> token ids given on the command line, bit-exact with the numpy reference;
> the chat lands with M3 ([ROADMAP.md](ROADMAP.md)).

## Planned usage

```sh
token0 convert ~/models/Qwen3-0.6B -o models/qwen3-0.6b.t0   # safetensors -> .t0
token0 run models/qwen3-0.6b.t0                              # boot it under QEMU/KVM
```

```
token0 0.2.0  8 cores  AVX2  qwen3-0.6b q8_0  28 layers
> what is the capital of france?
The capital of France is Paris.
[14 tokens, 96.4 tok/s]
>
```

Options go on the Multiboot command line (`prompt=`, `max_tokens=`,
`threads=`, `think`...), so the same kernel serves the interactive chat and
scripted benchmarks.

## How it works

- A Multiboot 1 loader (QEMU's `-kernel`, GRUB) loads the flat kernel at
  1 MiB and the model file as module 0.
- The kernel switches to long mode with identity-mapped 2 MiB pages, turns on
  SSE/AVX, and wakes every core with INIT-SIPI-SIPI.
- Weights stay where the loader put them: Q8_0 matrices (int8 rows, f16 block
  scales) streamed through an AVX2 int8 dot product, every matmul split by
  rows across the cores.
- The tokenizer (byte-level BPE with a prebuilt merge hash table) and the
  Qwen3 chat template run in the kernel too.

More in [brain/BRAIN.md](brain/BRAIN.md).

## Development

Toolchain through [mise](https://mise.jdx.dev): NASM, Python and uv. QEMU
comes from the system (`qemu-system-x86_64`).

```sh
mise install
mise run build      # build/token0.bin
mise run test       # host-tool tests and QEMU boot tests
mise run check      # the gate
mise run coverage   # line coverage of the host tools
```

## Licence

MIT OR WTFPL, at your option ([LICENSE](LICENSE)).
