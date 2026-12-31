# Testing

`mise run test` builds the CLI and kernel and starts the Blood suite in
`host/*_tests.blood`. [The launcher](../../scripts/test.sh) creates a private
directory, runs `tiny --seed 3`, converts the checkpoint with a 128-token
context and cleans up on exit. Use `mise run test -- --tag cli` for CLI tests.

## Independent expectations

[The fixture generator](../../tests/oracle/generate.py) converts the same
seeded checkpoint with NumPy. [The vectors](../../tests/golden/) are tab-separated
text so changes can be reviewed. The model hashes cover every byte of both
the default and short-context conversions. The CLI and NASM kernel must each
match the greedy IDs and exact float32 bits of the winning logits.
Chat vectors record prompt IDs and reply bytes. Tokenizer vectors store
hex-encoded input and Hugging Face IDs, with a dash for an empty sequence.
Blood checks byte round trips and every typing prefix of 413 inputs.

Regenerate the tiny fixtures with `mise run golden`. This is the only step
that needs the Python oracle. mise provisions uv on demand and uv uses the
locked dependencies. Inspect the diff against the intended model or arithmetic
change before accepting new values.

## QEMU

- [Boot and inference](../../host/kernel_tests.blood) use KVM with the host CPU
  when available and TCG with `-cpu max` otherwise. COM1 goes to stdout.
  The debug-exit statuses are 1 for success, 253 for panic and 255 for an
  exception. Tests corrupt headers, dimensions and token tables, exercise
  context limits and compare AVX2, VNNI and multicore traces. They also
  cover worker limits, CPU topology, ACPI fallback and x2APIC.
- [Chat](../../host/chat_tests.blood) drives COM1 through pipes. It checks
  consecutive turns, command handling, editing, CRLF, thinking mode,
  type-ahead and rollback, including sleeping workers waking on a new turn.
- [Boot media](../../host/iso_tests.blood) exercise the PS/2 keyboard, both
  Multiboot headers, BIOS and UEFI. The tests decode QEMU screen dumps with
  the kernel font before and after scrolling. The launcher skips unavailable
  ISO tools or firmware locally. CI requires both.

## Optional Qwen3 checks

Set `TOKEN0_MODEL` to a converted Qwen3-0.6B or 1.7B file and run
`mise run test -- --tag real`. Blood checks 513 tokenizer samples, then
compares both the kernel and CLI with the three NumPy predictions for that
model width. No checkpoint is downloaded by the suite.

Regenerate those files separately with local checkpoints. The two models
share the Qwen3 tokenizer. The original Qwen3-0.6B `tokenizer.json` has SHA-256
`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.

```sh
mise run golden -- --hf-dir ~/models/Qwen3-0.6B
mise run golden -- --model models/qwen3-0.6b.t0 --model models/qwen3-1.7b.t0
```

## Coverage

[The coverage task](../../scripts/coverage.sh) runs the CLI cases against an
unoptimized build with debug symbols. kcov merges the runs and jq checks that
every executable host source appears. `--check` enforces
`TOKEN0_COVERAGE_FLOOR` (98% by default). Each run produces HTML and
`--lcov` also writes `build/coverage.lcov`. The kernel and offline generator
are outside this metric. The full suite exercises the optimized CLI separately.

## Sources

- [Blood tests](../../host/), [vectors](../../tests/golden/), [oracle](../../tests/oracle/generate.py)
- [Launcher](../../scripts/test.sh), [coverage](../../scripts/coverage.sh), [tasks](../../mise.toml)
