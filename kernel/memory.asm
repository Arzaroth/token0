; Multiboot module 0 (the model) and a bump allocator over the RAM above it.

HEAP_ALIGN      equ 64
MAPPED_LIMIT    equ MAPPED_GIB << 30

mem_init:
    push rbx
    mov ebx, [mb_info]
    mov eax, bss_end
    mov [heap_ptr], rax
    test dword [rbx], 1 << 3
    jz .no_module
    cmp dword [rbx + 20], 0
    je .no_module
    mov esi, [rbx + 24]
    mov eax, [rsi]
    mov [module_base], rax
    mov edx, [rsi + 4]
    sub rdx, rax
    mov [module_size], rdx
    mov rcx, rax
    and rcx, ~(PAGE_SIZE - 1)
    mov [warm_next], rcx
    add rax, rdx
    mov [warm_end], rax
    mov eax, [rsi + 4]
    cmp rax, [heap_ptr]
    jbe .no_module
    mov [heap_ptr], rax
.no_module:
    mov rax, [heap_ptr]
    add rax, (1 << 21) - 1
    and rax, ~((1 << 21) - 1)
    mov [heap_ptr], rax
    test dword [rbx], 1 << 6
    jz .upper_only
    mov esi, [rbx + 48]
    mov ecx, [rbx + 44]
    add rcx, rsi
.entry:
    cmp rsi, rcx
    jae .upper_only
    cmp dword [rsi + 20], 1
    jne .next
    mov rdx, [rsi + 4]
    mov r8, rdx
    add r8, [rsi + 12]
    cmp rax, rdx
    jb .next
    cmp rax, r8
    jae .next
    mov [heap_end], r8
    jmp .clamp
.next:
    mov edx, [rsi]
    lea rsi, [rsi + rdx + 4]
    jmp .entry
.upper_only:
    mov edx, [rbx + 8]
    shl rdx, 10
    add rdx, 1 << 20
    mov [heap_end], rdx
.clamp:
    mov rdx, MAPPED_LIMIT
    cmp [heap_end], rdx
    jbe .done
    mov [heap_end], rdx
.done:
    mov rax, [heap_end]
    cmp rax, [heap_ptr]
    ja .ok
    mov rsi, str_no_memory
    jmp panic
.ok:
    pop rbx
    ret

; rdi = bytes. Returns rax = 64-byte aligned block. Panics when RAM runs out.
alloc:
    mov rax, [heap_ptr]
    add rax, HEAP_ALIGN - 1
    and rax, ~(HEAP_ALIGN - 1)
    lea rdx, [rax + rdi]
    cmp rdx, [heap_end]
    ja .out
    mov [heap_ptr], rdx
    ret
.out:
    mov rsi, str_out_of_memory
    jmp panic

; rsi = message. Prints it and stops: QEMU exits with status 253.
panic:
    push rsi
    mov rsi, str_panic
    call puts
    pop rsi
    call puts
    call put_newline
    mov edi, 0x7E
    jmp qemu_exit

str_panic:          db "panic: ", 0
str_no_memory:      db "no usable RAM above the kernel and the model", 0
str_out_of_memory:  db "out of memory", 0
