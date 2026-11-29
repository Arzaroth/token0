# Host tools

The `token0` command (`src/token0/cli.py`). Today it prints its version
(`--version`) and help.

Planned subcommands, from [ROADMAP.md](../../ROADMAP.md):

- `convert` (M1): safetensors and `tokenizer.json` to a `.t0` file.
- `tiny` (M1): a random `.t0` for tests.
- `reference` (M1): numpy forward pass and greedy generation over a `.t0`.
- `run` (M2): boot the kernel with a model under QEMU.

## Sources

- `src/token0/cli.py`
