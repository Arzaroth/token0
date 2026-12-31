# Host tools

`mise run host` compiles the Blood package in `host/` into `build/token0`.
Run `build/token0 --version` to check the release. The CLI and the kernel
banner report the same version. Existing version 1 `.t0` files work with the
native CLI. Blood tests use committed vectors. Only fixture regeneration
uses the Python package in `tests/oracle`.

| Command | Behaviour |
|---|---|
| `convert DIR -o FILE [--ctx N]` | Convert a tied-embedding Qwen3 checkpoint to a version 1 `.t0`. The directory contains config.json, tokenizer.json and one or more BF16, F16 or F32 safetensors files. The RoPE table defaults to 4096 positions. |
| `tiny DIR [--seed N]` | Write a two-layer checkpoint with a 256-wide hidden state and a BPE vocabulary trained on a built-in corpus. The same seed reproduces the weights within this Blood version. |
| `encode FILE --prompt TEXT` | Print chat prompt ids. Use `--raw` for text alone or `--think` to leave thinking enabled. |
| `reference FILE --prompt TEXT [-n N]` | Generate greedily. `--tokens IDS` instead feeds literal ids without stopping on special tokens. `--trace` prints each winning id and its float32 bits. `--f32 DIR` compares the first logits with a float64 forward pass over the original checkpoint. |
| `run FILE [WORDS...]` | Replace the CLI process with QEMU. Use KVM and the host CPU if accessible, otherwise TCG and `-cpu max`. Defaults to `build/token0.bin`, 2 GiB and all available cores. `--vga` enables the display. |

The converter stores the loaded shards and assembled output in memory together.
Allow space for both. The reference loads the model and allocates a half-precision
KV cache for the requested prompt and generation. Input errors exit with status
1 and command usage errors with status 2. QEMU returns the guest debug-exit status.

## Sources

- [CLI](../../host/main.blood), [conversion](../../host/convert.blood), [checkpoint reader](../../host/checkpoint.blood), [tiny checkpoint](../../host/tiny.blood)
- [tokenizer](../../host/bpe.blood), [reference](../../host/reference.blood), [comparison](../../host/compare.blood), [CLI tests](../../host/cli_tests.blood)
