# Console

Output goes to COM1 and the VGA text screen at once through `putc`; helpers
`puts`, `put_bytes`, `put_hex`, `put_dec`, `put_newline` build on it and
preserve every register.

- **COM1** (`kernel/serial.asm`): 115200 8N1, FIFO on, polled. Bytes go out
  raw, so UTF-8 from the model reaches the terminal intact. `serial_poll`
  returns a waiting byte or -1. The FIFO stays off: enabling it empties it,
  and with QEMU's stdio that drops what was piped in before the kernel
  started.
- **VGA** (`kernel/console.asm`): 80x25 text at `0xB8000`, light grey on
  black, software scrolling, hardware cursor through ports `0x3D4/0x3D5`.
  UTF-8 continuation bytes are dropped and lead bytes shown as `?`.
- **Exit**: `qemu_exit` writes a status to port `0xF4`; with
  `-device isa-debug-exit,iobase=0xf4,iosize=4` QEMU exits with
  `(status << 1) | 1`. On real hardware the write does nothing and the core
  halts.
- **PS/2 keyboard** (`kernel/keyboard.asm`): status port `0x64`, data
  `0x60`, polled; scancode set 1 (the 8042's translation), US layout for
  `0x01-0x39`, both Shifts tracked, `0xE0` sequences and mouse bytes
  dropped. `read_line` is described in [the chat](../features/chat.md).
- **Line endings**: `putc` sends LF to COM1 as CR LF, so a raw terminal
  does not staircase.

## Sources

- `kernel/serial.asm`, `kernel/console.asm`, `kernel/keyboard.asm`, `kernel/main.asm`
