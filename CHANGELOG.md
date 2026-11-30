# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
