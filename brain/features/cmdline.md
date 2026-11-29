# Kernel command line

The Multiboot command line (QEMU `-append`, GRUB's `multiboot` line) carries
the kernel's options as words.

| Option | Effect |
|---|---|
| `exit` | Print the banner and exit through the debug-exit port |

Planned: `tokens=`, `prompt=`, `max_tokens=`, `threads=`, `think`, `bench`.

## Sources

- `kernel/main.asm`
