# Host tools

The `token0` command (`tests/oracle/token0/cli.py`).

| Command | Does |
|---|---|
| `token0 convert DIR -o FILE [--ctx N]` | Hugging Face Qwen3 checkpoint (config.json, tokenizer.json, BF16 safetensors) to a `.t0` file; `--ctx` sets the RoPE table length (4096) |
| `token0 tiny DIR [--seed N]` | a random Qwen3-shaped checkpoint (2 layers, dim 256, about 490 tokens trained on a built-in corpus) in the same Hugging Face layout |
| `token0 encode FILE --prompt TEXT` | token ids of the chat prompt (`--raw` without the template, `--think` with thinking on) |
| `token0 run FILE [WORDS...]` | boot `build/token0.bin` under QEMU with the model as module 0 and the words as the kernel command line: KVM and `-cpu host` when available, `-m 2G`, every host core (`--smp`), serial on the terminal with the QEMU monitor on `Ctrl-A c` (`--vga` also opens the screen) |
| `token0 reference FILE --prompt TEXT \| --tokens IDS [-n N]` | greedy generation with the numpy reference; `--tokens` feeds ids as they are and does not stop at `<\|im_end\|>`; `--f32 DIR` also prints the cosine between the quantised and float64 next-token logits |

Errors (missing file, bad header, wrong checkpoint) print `token0: <reason>`
and exit 1.

Qwen3-0.6B converts in about 10 s to a 646 MB file, Qwen3-1.7B (two
safetensors shards) in about a minute to 1.84 GB; both match the reference
bit for bit. The reference is slow
(about 5 s per token on the real model, mostly the LM head); it exists to be
exact, not fast.

## Sources

- [tests/oracle/token0/cli.py](../../tests/oracle/token0/cli.py), [tests/oracle/token0/convert.py](../../tests/oracle/token0/convert.py), [tests/oracle/token0/tiny.py](../../tests/oracle/token0/tiny.py),
  [tests/oracle/token0/reference.py](../../tests/oracle/token0/reference.py)
