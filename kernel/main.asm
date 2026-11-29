; Kernel entry after long mode: banner, CPU check, model, then the requested mode.

DEBUG_EXIT_PORT equ 0xF4
DEFAULT_GEN     equ 16

kmain:
    call vga_clear
    mov rsi, str_banner
    call puts
    call put_newline
    cmp dword [mb_magic], MB_BOOT_MAGIC
    je .multiboot
    mov rsi, str_no_multiboot
    jmp panic
.multiboot:
    mov ebx, [mb_info]
    test dword [rbx], 1 << 2
    jz .no_cmdline
    mov esi, [rbx + 16]
    mov rdi, cmdline_buf
    mov [cmdline], rdi
    mov ecx, CMDLINE_MAX - 1
.copy:
    lodsb
    test al, al
    jz .copied
    stosb
    loop .copy
.copied:
    mov byte [rdi], 0
    mov rsi, str_cmdline
    call puts
    mov rsi, [cmdline]
    call puts
    call put_newline
    mov rsi, str_opt_prompt
    call cmdline_value
    test rax, rax
    jz .no_cmdline
    mov [prompt_text], rax
    mov byte [rax - (str_opt_prompt_end - str_opt_prompt)], 0
.no_cmdline:
    mov rsi, str_exit
    call cmdline_flag
    jnc .run
    xor edi, edi
    jmp qemu_exit
.run:
    call tsc_calibrate
    call mem_init
    call smp_init
    call smp_print
    call model_init
    call model_print
    call boot_print
    mov rsi, str_opt_tokens
    call cmdline_value
    test rax, rax
    jz .chat
    mov rsi, rax
    call run_tokens
    xor edi, edi
    jmp qemu_exit
.chat:
    call chat_init
    mov rax, [prompt_text]
    test rax, rax
    jnz chat_prompt
    call chat_loop

; Time since power-on (the TSC starts at reset) and since the kernel started.
boot_print:
    mov rsi, str_ready
    call puts
    rdtsc
    shl rdx, 32
    or rax, rdx
    push rax
    mov rdi, rax
    call put_ms
    mov rsi, str_ready_kernel
    call puts
    pop rdi
    sub rdi, [t_boot]
    call put_ms
    mov rsi, str_ready_end
    call puts
    ret

; Needs XSAVE, AVX, AVX2 and F16C. Runs before any of them is switched on.
cpu_check:
    push rbx
    mov eax, 1
    cpuid
    and ecx, (1 << 26) | (1 << 28) | (1 << 29)
    cmp ecx, (1 << 26) | (1 << 28) | (1 << 29)
    jne .missing
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, 1 << 5
    jz .missing
    pop rbx
    ret
.missing:
    mov rsi, str_no_avx2
    jmp panic

; rsi = comma-separated token ids. Feeds them, then greedy-generates n= tokens
; (default 16), printing "gen <id> <logit bits>" per token.
run_tokens:
    push rbx
    push r12
    push r13
    mov r12, rsi
.feed:
    mov rsi, r12
    call parse_u64
    cmp rsi, r12
    je .bad_list
    mov r12, rsi
    mov rdi, rax
    call forward_checked
    cmp byte [r12], ','
    jne .fed
    inc r12
    jmp .feed
.fed:
    mov r13, DEFAULT_GEN
    mov rsi, str_opt_n
    call cmdline_value
    test rax, rax
    jz .gen
    mov rsi, rax
    call parse_u64
    mov r13, rax
.gen:
    test r13, r13
    jz .done
    mov rdi, [logits]
    mov rsi, [vocab]
    call argmax
    mov rbx, rax
    mov rsi, str_gen
    call puts
    mov rdi, rbx
    call put_dec
    mov al, ' '
    call putc
    mov rax, [logits]
    mov edi, [rax + rbx * 4]
    call put_hex
    call put_newline
    dec r13
    jz .done
    mov rdi, rbx
    call forward_checked
    jmp .gen
.done:
    pop r13
    pop r12
    pop rbx
    ret
.bad_list:
    mov rsi, str_bad_tokens
    jmp panic

; rdi = token. forward, after checking the id and the room left in the context.
forward_checked:
    cmp rdi, [vocab]
    jae .bad_id
    mov rax, [pos]
    cmp rax, [ctx]
    jae .full
    jmp forward
.bad_id:
    mov rsi, str_bad_token_id
    jmp panic
.full:
    mov rsi, str_tokens_ctx
    jmp panic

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
str_opt_tokens:   db "tokens=", 0
str_opt_n:        db "n=", 0
str_bad_tokens:   db "tokens= expects comma-separated token ids", 0
str_bad_token_id: db "token id past the vocabulary", 0
str_tokens_ctx:   db "tokens= runs past the context (ctx=)", 0
str_gen:          db "gen ", 0
str_ready:        db "ready: ", 0
str_ready_kernel: db " ms after power-on, ", 0
str_ready_end:    db " ms in the kernel", 10, 0
str_no_multiboot: db "not booted by a Multiboot loader", 0
str_no_avx2:      db "this CPU lacks AVX2 or F16C", 0
