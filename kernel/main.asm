; Kernel entry after long mode: banner, CPU check, model, then the requested mode.

DEBUG_EXIT_PORT equ 0xF4
DEFAULT_GEN     equ 16

kmain:
    call multiboot2_adopt
    call console_init
    mov rsi, str_banner
    call puts
    call put_newline
    call fb_print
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
    call simd_select
    call mem_init
    call smp_init
    call smp_print
    call model_init
    call model_print
    call boot_print
    mov rsi, str_opt_bench
    call cmdline_value
    test rax, rax
    jz .not_bench
    mov rsi, rax
    call run_bench
    xor edi, edi
    jmp qemu_exit
.not_bench:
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

; Picks the matvec loop: VNNI when CPUID has AVX512F, AVX512VL and
; AVX512_VNNI and the command line does not say novnni.
simd_select:
    push rbx
    mov qword [matvec_impl], matvec_rows_avx2
    mov qword [matmat_impl], matmat_avx2
    mov qword [act_bias], 0
    mov qword [prefill_max], PREFILL_AVX2
    mov qword [simd_name], str_avx2
    mov eax, 7
    xor ecx, ecx
    cpuid
    and ebx, (1 << 31) | (1 << 16)
    cmp ebx, (1 << 31) | (1 << 16)
    jne .chosen
    test ecx, 1 << 11
    jz .chosen
    mov rsi, str_opt_novnni
    call cmdline_flag
    jc .chosen
    mov qword [matvec_impl], matvec_rows_vnni
    mov qword [matmat_impl], matmat_vnni
    mov qword [act_bias], 0x80
    mov qword [prefill_max], PREFILL_MAX
    mov qword [simd_name], str_vnni
.chosen:
    pop rbx
    ret

; rsi = comma-separated token ids. Feeds them, then greedy-generates n= tokens
; (default 16), printing "gen <id> <logit bits>" per token.
run_tokens:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov rdi, [ctx]
    shl rdi, 2
    call alloc
    mov rbx, rax
    xor r13d, r13d
.parse:
    mov rsi, r12
    call parse_u64
    cmp rsi, r12
    je .bad_list
    mov r12, rsi
    cmp rax, [vocab]
    jae .bad_id
    mov rcx, [pos]
    add rcx, r13
    cmp rcx, [ctx]
    jae .full
    mov [rbx + r13 * 4], eax
    inc r13
    cmp byte [r12], ','
    jne .parsed
    inc r12
    jmp .parse
.parsed:
    mov rdi, rbx
    mov rsi, r13
    mov edx, 1
    call prefill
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
    mov esi, 1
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
.bad_id:
    mov rsi, str_bad_token_id
    jmp panic
.full:
    mov rsi, str_tokens_ctx
    jmp panic

; rdi = token, rsi = logits flag. forward, after checking the id and the room left in the context.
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

; rsi = "P,N". After one untimed pass (under a hypervisor the first touch of
; each page is slow), feeds P tokens (ids 0, 1, 2... modulo the vocabulary),
; greedy-decodes N, and prints both rates.
run_bench:
    push rbx
    push r12
    push r13
    push r14
    call parse_u64
    mov r12, rax
    xor r13d, r13d
    cmp byte [rsi], ','
    jne .sized
    inc rsi
    call parse_u64
    mov r13, rax
.sized:
    mov rax, [ctx]
    sub rax, 1
    sub rax, r12
    jb .too_long
    cmp r13, rax
    jbe .fits
.too_long:
    mov rsi, str_bench_ctx
    jmp panic
.fits:
    lea rdi, [r12 * 4 + 4]
    call alloc
    mov r14, rax
    xor ebx, ebx
.ids:
    cmp rbx, r12
    jae .warm
    mov rax, rbx
    xor edx, edx
    div qword [vocab]
    mov [r14 + rbx * 4], edx
    inc rbx
    jmp .ids
.warm:
    xor edi, edi
    mov esi, 1
    call forward
    mov qword [pos], 0
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_start], rax
    mov rdi, r14
    mov rsi, r12
    mov edx, 1
    call prefill
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_prefilled], rax
    xor ebx, ebx
.decode:
    cmp rbx, r13
    jae .decoded
    mov rdi, [logits]
    mov rsi, [vocab]
    call argmax
    mov rdi, rax
    mov esi, 1
    call forward
    inc rbx
    jmp .decode
.decoded:
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_decoded], rax
    mov rsi, str_bench
    call puts
    mov rdi, r12
    call put_dec
    mov rsi, str_bench_prefill
    call puts
    mov rdi, r12
    mov rsi, [t_prefilled]
    sub rsi, [t_start]
    call put_rate
    mov rsi, str_bench_tps
    call puts
    mov rdi, r13
    call put_dec
    mov rsi, str_bench_decode
    call puts
    mov rdi, r13
    mov rsi, [t_decoded]
    sub rsi, [t_prefilled]
    call put_rate
    mov rsi, str_bench_end
    call puts
    pop r14
    pop r13
    pop r12
    pop rbx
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
str_opt_tokens:   db "tokens=", 0
str_opt_n:        db "n=", 0
str_bad_tokens:   db "tokens= expects comma-separated token ids", 0
str_bad_token_id: db "token id past the vocabulary", 0
str_tokens_ctx:   db "tokens= runs past the context (ctx=)", 0
str_opt_bench:    db "bench=", 0
str_bench:        db "bench: ", 0
str_bench_prefill: db " prefill at ", 0
str_bench_tps:    db " tok/s, ", 0
str_bench_decode: db " decode at ", 0
str_bench_end:    db " tok/s", 10, 0
str_bench_ctx:    db "bench= needs more context than ctx= gives", 0
str_gen:          db "gen ", 0
str_ready:        db "ready: ", 0
str_ready_kernel: db " ms after power-on, ", 0
str_ready_end:    db " ms in the kernel", 10, 0
str_no_multiboot: db "not booted by a Multiboot loader", 0
str_no_avx2:      db "this CPU lacks AVX2 or F16C", 0
str_opt_novnni:   db "novnni", 0
str_avx2:         db "AVX2", 0
str_vnni:         db "AVX-512 VNNI", 0
