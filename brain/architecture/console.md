# Console

Output goes to COM1 and the screen at once through `putc`; helpers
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
- **Framebuffer** (`kernel/framebuffer.asm`): `console_init` picks it when
  the Multiboot info has a framebuffer (flag bit 12) of type RGB at 32 bpp
  that ends inside the identity map; otherwise it clears the VGA text
  screen. GRUB hands one over under UEFI (see
  [boot media](../features/boot-media.md)). The text is light grey (`0xAA`
  per channel, placed by the info's colour fields, which GRUB stores at
  offset 112, not the 110 of the spec) on black, in token0's own 8x16 font
  (`kernel/font.asm`: printable ASCII drawn by hand as `0b` rows, capitals
  on rows 2-11, x-height 5-11, descenders down to 14; a comment ending in
  `\` would continue onto the next row in NASM, hence `; 0x5C backslash`),
  each font pixel drawn as a square of `min(width / 1280, height / 720)`
  pixels, at least 1: 1080p gives 240x67 cells, 2560x1600 gives 160x50.
  The characters live in `fb_text`; scrolling shifts it and redraws every
  cell, so video memory is never read. The cursor is an underline in the
  cell's last two rows. The framebuffer's 2 MiB pages are switched to PAT
  entry 1 (write-combining) and the TLB flushed. Bytes follow the VGA
  rules; other control bytes show as spaces. `kmain` prints
  `screen: WxH framebuffer` after the banner in this mode only.
- `screen_putc` sends a byte to whichever screen is active; the keyboard
  echo uses it.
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

- `kernel/serial.asm`, `kernel/console.asm`, `kernel/framebuffer.asm`, `kernel/font.asm`,
  `kernel/keyboard.asm`, `kernel/main.asm`
