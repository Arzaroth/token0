; token0 - a bare-metal x86-64 kernel that boots into a language model.
; Flat binary loaded by a Multiboot 1 loader through the a.out kludge.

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

%include "boot.asm"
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
