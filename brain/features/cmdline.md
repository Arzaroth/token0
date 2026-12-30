# Kernel command line

The Multiboot command line (QEMU `-append`, GRUB's `multiboot2` line) carries
the kernel's options as words.

| Option | Effect |
|---|---|
| `exit` | Print the banner and exit through the debug-exit port, before loading anything |
| `ctx=N` | KV cache length in positions (default 2048, at most the file's RoPE table) |
| `tokens=A,B,C` | Feed these token ids, then greedy-generate and exit; panics on a malformed list, an id past the vocabulary, or running past the context |
| `n=N` | How many tokens `tokens=` generates (default 16); in the chat, the most per reply (default: the context) |
| `think` | Start the chat with thinking on (as `/think`) |
| `prompt=TEXT` | One chat turn with the rest of the command line as the message, then exit; must come last |
| `threads=N` | Use at most N cores (default: all) |
| `bench=P,N` | One untimed pass, then prefill P tokens (in blocks, like a prompt) and decode N; print `bench: P prefill at X tok/s, N decode at Y tok/s` and exit |
| `novnni` | Use the AVX2 matmul loops even when the CPU has AVX-512 VNNI (prefill blocks of 8 instead of 16) |
| `x2apic` | Switch the APIC to x2APIC mode when the CPU has it (firmware may already have) |
| `print_tokens` | Print each chat turn's prompt ids (`prompt ids: ...`) and those typed ahead (`ahead ids: ...`) |
| (none of `tokens=`, `prompt=`) | Boot into the [chat](chat.md) |

`tokens=` prints one line per generated token, `gen <id> <bits>`, where
`<bits>` is the f32 logit of that token as 16 hex digits, for exact
comparison with `token0 reference`.


## Sources

- [kernel/main.asm](../../kernel/main.asm), [kernel/cmdline.asm](../../kernel/cmdline.asm), [kernel/model.asm](../../kernel/model.asm), [kernel/chat.asm](../../kernel/chat.asm)
