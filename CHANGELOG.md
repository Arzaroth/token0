# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.9.0] - 2026-12-31

### Added

- `build/token0 reference --trace` prints each generated token ID and the
  exact bits of its winning logit in the kernel's serial format.
- `mise run golden` regenerates the independent NumPy and Hugging Face test
  vectors on demand.

### Changed

- Build the converter, tokenizer, reference, tiny checkpoint generator and
  QEMU launcher as a native Blood CLI with `mise run build`. Run `build/token0`
  in place of the Python entry point. The kernel behavior and `.t0` format
  are unchanged. Existing models work without reconversion.
- Tiny checkpoints use Blood's random generator. A fixed seed remains
  repeatable but produces different weights from the Python generator.
- Host and QEMU tests run in Blood against committed reference vectors.
  `mise run test` and `mise run coverage` run without Python. Coverage uses
  kcov and jq and enforces a 98% line coverage floor for the host CLI.

## [0.8.2] - 2026-12-03

### Fixed

- Booted from the ISO under UEFI, the kernel waits for every core the ACPI
  MADT lists, as under BIOS: GRUB now loads it through Multiboot2, which
  hands over the RSDP that UEFI keeps out of low memory. Before, the count
  came from CPUID and a busy host could still leave a core out. QEMU's
  `-kernel` keeps booting it through Multiboot 1.

## [0.8.1] - 2026-12-01

### Fixed

- Under UEFI (no MADT in reach) the kernel sometimes came up on fewer cores
  than the machine has, one boot in five or so on a busy KVM host: it
  stopped waiting for the other cores 10 ms after starting them even when
  none had checked in yet. It now waits for the first one (100 ms at most)
  before deciding the count has settled.

## [0.8.0] - 2026-12-01

### Changed

- The UEFI framebuffer console scrolls about 8x faster (at 1080p a
  scrolled line drops from about 2.3 ms to 0.25 ms): it redraws only the
  cells that changed, eight pixels to a store, a pixel line at a time.
- The kernel is ready in about 10 ms instead of 35 under KVM (44 on one
  core): the TSC is calibrated while the other cores start,
  modern CPUs get no 10 ms delay between INIT and STARTUP (as in Linux),
  and the start-up stops waiting as soon as the last core checks in.
- The KV cache is stored as f16 instead of f32: half the memory (224 MiB
  for Qwen3-0.6B at 2048 positions) and faster decode and prefill at long
  context. The numpy reference rounds K and V the same way.
- Prompts are prefilled in blocks: each weight row is read once and dotted
  against up to 16 prompt tokens (8 without AVX-512 VNNI), with the same
  bits as token by token. Chat prompts, `prompt=`, `tokens=` and `bench=`
  prefill about 1.5x faster on one thread and 3x on four with Qwen3-0.6B.
- The chat works while you type: waiting for a key, the kernel reads the
  whole model once so the hypervisor maps it, then feeds the next turn's
  `<|im_start|>user` and every finished word of the line into the cache.
  Enter only has the last word and the closing template left to feed, and
  a backspace past a fed word rolls it back. Replies are unchanged, token
  for token. The status line counts the tokens fed after Enter and says how
  many were typed ahead; `print_tokens` also prints their ids. With
  Qwen3-0.6B on four cores, the first reply after boot starts 29 ms after
  Enter instead of 108 when the host backs the guest with 4 KiB pages, and
  about 29 instead of 50 on later turns.

### Fixed

- Serial output no longer stalls the boot core for a whole byte time
  (about 87 us at 115200 baud) on every character: the UART's 16-byte FIFO
  is on, and the kernel waits only once 16 bytes are in flight. With input
  already waiting at boot, as with text piped into QEMU, the FIFO stays off
  so no byte is lost.
- The keyboard works on machines without a COM1 port. The kernel used to
  read the missing port's `0xFF` as typed input and fill the line with it.
- On a busy host the kernel sometimes booted with fewer cores than the VM
  has: it now reads the core count from the ACPI MADT and waits for all of
  them (100 ms at most). Cores on a second socket are counted too.

## [0.7.0] - 2026-11-30

### Added

- Releases carry bootable ISOs with Qwen3-0.6B and Qwen3-1.7B; the README
  says how to boot them, including from a Ventoy stick.
- UEFI boots show the chat on screen: the kernel draws a text console on
  the firmware's framebuffer at its native resolution (token0's own 8x16
  font, scaled up on large screens). BIOS boots keep VGA text.

## [0.6.0] - 2026-11-30

### Added

- Qwen3-1.7B runs and matches the reference bit for bit (boot with
  `-m 4G`); the real-model test boots with 4 GiB.

## [0.5.0] - 2026-11-30

### Changed

- Kernel: prompt tokens before the last skip the vocabulary projection, so
  prefill streams about a quarter less memory per token (about +25% to +40%).
- New boot-sector icon.

## [0.4.0] - 2026-11-29

### Added

- `mise run iso`: a bootable hybrid BIOS + UEFI ISO with GRUB, the kernel
  and a model.

## [0.3.0] - 2026-11-29

### Added

- Kernel: `bench=P,N` measures prefill and decode rates.
- Kernel: an AVX-512 VNNI matvec on CPUs that have it (`novnni` to opt out).

### Changed

- Kernel: the weight stream is prefetched, about 9% faster on one thread.

## [0.2.0] - 2026-11-29

### Added

- Kernel: every core works on each token (matmuls by rows, attention by
  heads) with bit-identical results; `threads=` caps the cores; idle cores
  sleep until the next turn. `x2apic` forces x2APIC mode.
- Kernel: boot time and prefill/decode tokens per second, timed with the TSC.

### Fixed

- Kernel: words inside `prompt=` are no longer read as options.
- Kernel: `tokens=` is bounded by the context and the vocabulary.
- Kernel: the model header is validated before it is trusted.
- Kernel: a CPU without AVX2 gets a message instead of a fault.
- Kernel: other cores start with caches on, in x2APIC mode when firmware
  left it on, and timer waits give up instead of hanging.
- `token0 convert` refuses weight blocks whose f16 scale overflows.

## [0.1.0] - 2026-11-29

### Added

- `token0 convert`: Qwen3 Hugging Face checkpoints to `.t0` model files
  (Q8_0 weights, tokenizer tables, RoPE table).
- `token0 tiny`: a small random Qwen3-shaped checkpoint for tests.
- `token0 encode` and `token0 reference`: the kernel's tokenizer and a numpy
  forward pass with the kernel's exact arithmetic, with greedy generation.
- `token0 run`: boot the kernel with a model under QEMU.
- Kernel: loads a `.t0` model passed as Multiboot module 0 and runs
  Qwen3 inference on one core with AVX2; `tokens=`, `n=` and `ctx=` on the
  command line generate greedily from token ids.
- Kernel: boots into a multi-turn chat over COM1, VGA and the PS/2
  keyboard, with Qwen3's template, `/clear`, `/think`, `/nothink`, `/halt`;
  `prompt=` runs one turn; `think` and `print_tokens` options.
