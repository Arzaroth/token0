; Zero-initialised kernel state. Page tables first so they stay 4 KiB aligned.

pml4:       resb 4096
pdpt:       resb 4096
page_dirs:  resb MAPPED_GIB * 4096
idt:        resb 32 * 16
            alignb 64
stack:      resb STACK_SIZE
stack_top:
mb_magic:   resd 1
mb_info:    resd 1
cmdline:    resq 1
vga_pos:    resq 1
num_buf:    resb 32
