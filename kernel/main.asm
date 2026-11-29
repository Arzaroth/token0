; Kernel entry after long mode: banner, command line, then the chat.

DEBUG_EXIT_PORT equ 0xF4

kmain:
    call serial_init
    call vga_clear
    mov rsi, str_banner
    call puts
    call put_newline
    cmp dword [mb_magic], MB_BOOT_MAGIC
    jne .no_multiboot
    mov ebx, [mb_info]
    test dword [rbx], 1 << 2
    jz .no_cmdline
    mov esi, [rbx + 16]
    mov [cmdline], rsi
    mov rsi, str_cmdline
    call puts
    mov rsi, [cmdline]
    call puts
    call put_newline
.no_cmdline:
    mov rsi, str_exit
    call cmdline_has
    jnc .idle
    xor edi, edi
    jmp qemu_exit
.no_multiboot:
    mov rsi, str_no_multiboot
    call puts
.idle:
    cli
    hlt
    jmp .idle

; rsi = NUL-terminated word. CF set when the command line contains it.
cmdline_has:
    mov rdi, [cmdline]
    test rdi, rdi
    jz .no
.start:
    mov rcx, rsi
    mov rdx, rdi
.cmp:
    mov al, [rcx]
    test al, al
    jz .yes
    cmp al, [rdx]
    jne .next
    inc rcx
    inc rdx
    jmp .cmp
.next:
    cmp byte [rdi], 0
    je .no
    inc rdi
    jmp .start
.yes:
    stc
    ret
.no:
    clc
    ret

; edi = status. QEMU's isa-debug-exit ends with (status << 1) | 1.
qemu_exit:
    mov eax, edi
    out DEBUG_EXIT_PORT, al
.hang:
    cli
    hlt
    jmp .hang

vga_attr:         db 0x07
str_banner:       db "token0 ", VERSION, 0
str_cmdline:      db "cmdline: ", 0
str_exit:         db "exit", 0
str_no_multiboot: db "not booted by a Multiboot loader", 10, 0
