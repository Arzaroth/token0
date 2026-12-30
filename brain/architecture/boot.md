# Boot

1. **Multiboot header** (`kernel/token0.asm`): magic `0x1BADB002`, flags
   "memory info", "video mode" and "a.out kludge", so the header carries
   `load_addr` (1 MiB), `load_end_addr`, `bss_end_addr` and the entry point,
   then the video request: EGA text preferred, no size, depth 32. The loader
   zeroes the BSS. GRUB reads the request as "text where the platform has
   it, a framebuffer otherwise"; QEMU's `-kernel` ignores it and prints
   `multiboot knows VBE. we don't` on stderr. A **Multiboot2 header**
   follows it (magic `0xE85250D6`, 8-byte aligned): an address tag with the
   same load, load-end and BSS-end addresses, an entry tag pointing at the
   same `entry32`, and an optional framebuffer tag (any size, depth 32):
   without it GRUB accepts only EGA text, which UEFI has not, and passes no
   framebuffer. The tag makes GRUB pick a graphics mode, so the ISO's
   `grub.cfg` asks for text under BIOS ([boot media](../features/boot-media.md)).
   QEMU's `-kernel` takes the first header, GRUB's `multiboot2` the second.
2. **32-bit entry** (`entry32`, `kernel/boot.asm`): saves the Multiboot magic
   and info pointer, builds the page tables in the BSS: one PML4 entry, one
   PDPT with 64 entries, 64 page directories of 2 MiB pages identity-mapping
   0 to 64 GiB. Entries from 3 to 4 GiB get PCD|PWT (MMIO, local APIC).
3. **Long mode**: GDT (null, 64-bit code `0x08`, data `0x10`, 32-bit code
   `0x18` kept for the AP trampoline), CR4.PAE, CR3, EFER.LME, CR0.PG, far
   jump to `entry64`.
4. **64-bit entry**: segments, stack (64 KiB in the BSS), COM1, the CPU
   check (XSAVE, AVX, AVX2, F16C, or a panic: it must run before any AVX
   state is switched on), `cpu_enable_simd` (CR0.EM off, MP on, CR4
   OSFXSR, OSXMMEXCPT, OSXSAVE, XCR0 = x87|SSE|AVX plus the AVX-512 state
   when the CPU has it, MXCSR default), `cpu_set_pat` (the reset PAT with
   entry 1 turned from write-through to write-combining; every core runs
   both), then the IDT and `kmain`. Before paging the BSP also clears CR0.CD and NW.
5. **Multiboot2 info** (`multiboot2_adopt`, `kernel/multiboot2.asm`), the
   first thing `kmain` does: when the magic is `0x36D76289` it walks the
   tags and rewrites them into a Multiboot1-shaped block in the BSS
   (command line, module 0, memory info, memory map with up to 256 entries,
   framebuffer), then points `mb_info` at it and sets the Multiboot1 magic,
   so every later reader sees one layout. The ACPI RSDP tag (the v2 one
   when there is one) is copied to `mb_rsdp` for the [MADT](smp.md).

## Interrupt table

256 gates. The 32 CPU exception vectors share one handler that prints the
vector, error code, RIP and CR2 on the console, then writes `0x7F` to the
debug-exit port (QEMU exits with status 255) and halts. Vector `0x40` is the
AP wake-up IPI ([smp.md](smp.md)); every other vector just returns. Only a
sleeping AP ever has interrupts on.

## Command line

`kmain` copies the Multiboot command line (flag bit 2, field at offset 16)
into the kernel (4 KiB), since the AP trampoline or the heap may later
overwrite the loader's copy, and cuts it where `prompt=` starts: the
prompt's text is kept apart, and option lookups never see it. `cmdline_value("key=")` returns the text after a key
found at the start of a word, `cmdline_flag` tests for a bare word,
`parse_u64` reads a decimal (`kernel/cmdline.asm`). Options are listed in
[features/cmdline.md](../features/cmdline.md).

## After the banner

`kmain` picks the matmul loops and the prefill block size (`simd_select`),
sets up memory ([memory.md](memory.md)), wakes the other cores and
calibrates the TSC while they come up ([smp.md](smp.md)), loads the model,
prints its summary and `ready: <ms> ms after power-on, <ms> ms in the
kernel`, then runs the mode the command line asks for. Under KVM the
kernel's part is about 10 ms, most of it console output
([performance](performance.md#boot-time)); the rest of the time since
power-on is SeaBIOS and QEMU loading the 616 MiB module.

## Sources

- [kernel/token0.asm](../../kernel/token0.asm), [kernel/boot.asm](../../kernel/boot.asm), [kernel/main.asm](../../kernel/main.asm), [kernel/cmdline.asm](../../kernel/cmdline.asm),
  [kernel/bss.asm](../../kernel/bss.asm)
