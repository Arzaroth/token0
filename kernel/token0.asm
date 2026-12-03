; token0 - a bare-metal x86-64 kernel that boots into a language model.
; Flat binary loaded through the a.out kludge by a Multiboot 1 loader (QEMU's
; -kernel) or a Multiboot2 one (GRUB, which also hands over the RSDP).

%ifndef VERSION
%define VERSION "dev"
%endif

KERNEL_BASE     equ 0x100000
STACK_SIZE      equ 0x10000

MB_MAGIC        equ 0x1BADB002
MB_FLAGS        equ (1 << 1) | (1 << 2) | (1 << 16)
MB_VIDEO_TEXT   equ 1
MB_VIDEO_DEPTH  equ 32
MB_BOOT_MAGIC   equ 0x2BADB002
MB2_MAGIC       equ 0xE85250D6
MB2_ARCH_I386   equ 0
MB2_HDR_ADDRESS equ 2
MB2_HDR_ENTRY   equ 3
MB2_HDR_FB      equ 5
MB2_HDR_OPTIONAL equ 1

default abs
bits 32
org KERNEL_BASE

mb_header:
    dd MB_MAGIC
    dd MB_FLAGS
    dd -(MB_MAGIC + MB_FLAGS)
    dd mb_header
    dd KERNEL_BASE
    dd load_end
    dd bss_end
    dd entry32
    dd MB_VIDEO_TEXT, 0, 0, MB_VIDEO_DEPTH

    align 8
mb2_header:
    dd MB2_MAGIC
    dd MB2_ARCH_I386
    dd mb2_header_end - mb2_header
    dd 0x100000000 - (MB2_MAGIC + MB2_ARCH_I386 + (mb2_header_end - mb2_header))
    dw MB2_HDR_ADDRESS, 0
    dd 24
    dd mb2_header
    dd KERNEL_BASE
    dd load_end
    dd bss_end
    dw MB2_HDR_ENTRY, 0
    dd 12
    dd entry32
    dd 0
    dw MB2_HDR_FB, MB2_HDR_OPTIONAL
    dd 20
    dd 0, 0, MB_VIDEO_DEPTH
    dd 0
    dw 0, 0
    dd 8
mb2_header_end:

%include "boot.asm"
%include "multiboot2.asm"
%include "serial.asm"
%include "console.asm"
%include "framebuffer.asm"
%include "font.asm"
%include "cmdline.asm"
%include "memory.asm"
%include "acpi.asm"
%include "smp.asm"
%include "math.asm"
%include "model.asm"
%include "forward.asm"
%include "tokenizer.asm"
%include "keyboard.asm"
%include "chat.asm"
%include "main.asm"

load_end:

section .bss nobits align=4096 follows=.text
%include "bss.asm"
bss_end:
