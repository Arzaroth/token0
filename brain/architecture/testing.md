# Testing

`mise run test` builds both binaries, runs native Blood tests and runs pytest over `tests/`.

- **Host-tool tests** run the compiled CLI and compare with `tests/oracle/token0`.
- **Boot tests** (`tests/conftest.py`, `boot()`) start
  `qemu-system-x86_64 -kernel build/token0.bin -append <options>` with
  `-display none -serial stdio -no-reboot` and
  `-device isa-debug-exit,iobase=0xf4,iosize=4`, KVM and `-cpu host` when
  `/dev/kvm` is usable, `-cpu max` under TCG otherwise. COM1 is the test's
  stdout. The kernel ends the run through the debug-exit port, so a clean
  exit is status 1 and an exception is 255.
- **Tiny model**: session fixtures in `tests/conftest.py` write a random
  checkpoint with the NumPy oracle (`tiny_dir`), compare the two converters
  byte for byte (`tiny_model_path`,
  context 128) and read it back (`tiny_model`). Its tokenizer is a real
  Hugging Face `tokenizer.json`, so `tests/test_bpe.py` checks the encoder
  against the `tokenizers` library on fuzzed ASCII text.
- **Opt-in real model**: `TOKEN0_HF_DIR` points at a Qwen3 checkpoint
  directory (tokenizer parity with Qwen3's own tokenizer); `TOKEN0_MODEL` at
  its `.t0` (kernel parity).
- **Kernel parity** (`tests/test_kernel.py`): boots with the tiny model as
  `-initrd`, `tokens=... n=12`, and compares every `gen <id> <bits>` line
  with both NumPy and `build/token0 reference --trace`. Panics are tested by status 253
  and message: no module, a foreign module, a wrong version, bad dimensions,
  a truncated file, out-of-range header fields (zero kv heads, offsets past
  the file, a corrupt token index), a CPU without AVX2 (`-cpu qemu64`),
  malformed or oversized `tokens=`, and prompt words that look like
  options.
- **Chat** (`tests/test_chat.py`): pipes lines into COM1 and checks each
  reply against the reference running the same conversation (template,
  greedy generation, turn closing), the kernel's prompt ids against the host
  tokenizer, the commands, line editing, CRLF, the context limits and the
  timing lines. `boot_typed` (`tests/conftest.py`) waits for the first
  prompt and writes the input in pieces with pauses, so the kernel types
  ahead between them: the ids fed ahead must start the prompt ids, and the
  replies match the reference, with backspaces past fed words, a line that
  turns into a command, and 1 or 4 cores.
- **Cores** (`tests/test_smp.py`): the same bits with `-smp` 2, 3 and 8,
  `threads=` capping, and APs that went to sleep waking for the next turn
  (lines written half a second apart), in xAPIC and x2APIC mode, and a
  one-core-per-socket topology (`-smp 4,sockets=4`).
- **ISO** (`tests/test_iso.py`): builds a hybrid ISO with the tiny model
  and boots it under SeaBIOS and OVMF; skipped without `grub-mkrescue`.
- **Speed paths**: VNNI and `novnni` give the same bits, and so does a
  guest with AVX-512 hidden (`cpu_extra="-avx512f,..."`), which catches an
  EVEX instruction slipping into the AVX2 loops; prompts span several
  prefill blocks; `bench=` prints both rates and refuses a run longer than
  the context.

## Coverage

`scripts/coverage.sh` merges kcov runs of an unoptimized Blood build with debug
symbols. It checks every executable host source appears in the report. Separately,
pytest-cov measures lines and branches under `tests/oracle/token0`. Each must
reach `TOKEN0_COVERAGE_FLOOR` (98) with `--check`. The gate also exercises the
optimized CLI and native arithmetic tests.
The kernel is not measured yet ([TODO.md](../../TODO.md)).

## Sources

- [tests/](../../tests/), [scripts/coverage.sh](../../scripts/coverage.sh), [mise.toml](../../mise.toml)
