# Kernel command line

The Multiboot command line (QEMU `-append`, GRUB's `multiboot` line) carries
the kernel's options as words.

| Option | Effect |
|---|---|
| `exit` | Print the banner and exit through the debug-exit port, before loading anything |
| `ctx=N` | KV cache length in positions (default 2048, at most the file's RoPE table) |
| `tokens=A,B,C` | Feed these token ids, then greedy-generate and exit |
| `n=N` | How many tokens `tokens=` generates (default 16) |

`tokens=` prints one line per generated token, `gen <id> <bits>`, where
`<bits>` is the f32 logit of that token as 16 hex digits, for exact
comparison with `token0 reference`.

Planned: `prompt=`, `threads=`, `think`, `bench`.

## Sources

- `kernel/main.asm`, `kernel/cmdline.asm`, `kernel/model.asm`
