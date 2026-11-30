# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `token0 convert`: Qwen3 Hugging Face checkpoints to `.t0` model files
  (Q8_0 weights, tokenizer tables, RoPE table).
- `token0 tiny`: a small random Qwen3-shaped checkpoint for tests.
- Kernel: loads a `.t0` model passed as Multiboot module 0 and runs
  Qwen3 inference on one core with AVX2; `tokens=`, `n=` and `ctx=` on the
  command line generate greedily from token ids.
- Kernel: boots into a multi-turn chat over COM1, VGA and the PS/2
  keyboard, with Qwen3's template, `/clear`, `/think`, `/nothink`, `/halt`;
  `prompt=` runs one turn; `think` and `print_tokens` options.
- Kernel: every core works on each token (matmuls by rows, attention by
  heads) with bit-identical results; `threads=` caps the cores; idle cores
  sleep until the next turn.
- Kernel: boot time and prefill/decode tokens per second, timed with the TSC.
- Kernel: `bench=P,N` measures prefill and decode rates; an AVX-512 VNNI
  matvec on CPUs that have it (`novnni` to opt out); the weight stream is
  prefetched, about 9% faster on one thread.
- Kernel: prompt tokens before the last skip the vocabulary projection, so
  prefill streams about a quarter less memory per token.
- `mise run iso`: a bootable hybrid BIOS + UEFI ISO with GRUB, the kernel
  and a model.
- `token0 run`: boot the kernel with a model under QEMU.
- `token0 encode` and `token0 reference`: the kernel's tokenizer and a numpy
  forward pass with the kernel's exact arithmetic, with greedy generation.
