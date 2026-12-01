; The chat: Qwen3's template, greedy generation, a KV cache kept across turns.

LINE_MAX        equ 4096
USER_PREFIX     equ 5
PREFILL_SLACK   equ 16

chat_init:
    mov rdi, LINE_MAX + 64
    call alloc
    mov [line_buf], rax
    mov rdi, (LINE_MAX + 64) * 4
    call alloc
    mov [ids_buf], rax
    mov rax, [sp_im_start]
    mov [pf_prefix], eax
    mov rdi, pf_prefix + 4
    mov rsi, str_user
    mov edx, USER_PREFIX
    call encode
    inc rax
    mov [pf_prefix_n], rax
    mov rsi, str_opt_think
    call cmdline_flag
    setc byte [think_mode]
    mov rax, [ctx]
    mov [max_new], rax
    mov rsi, str_opt_n
    call cmdline_value
    test rax, rax
    jz .done
    mov rsi, rax
    call parse_u64
    test rax, rax
    jz .done
    mov [max_new], rax
.done:
    ret

; rsi = text, rdx = length. Encodes it and appends the ids at r12.
append_text:
    mov rdi, r12
    call encode
    lea r12, [r12 + rax * 4]
    ret

; rdi = special token slot (sp_*). Appends its id at r12.
%macro APPEND_SPECIAL 1
    mov rax, [%1]
    mov [r12], eax
    add r12, 4
%endmacro

; read_line's idle function while a chat line is typed: feeds the next turn's
; opening tokens (<|im_start|>user\n) into the cache ahead of the message, as
; one prefill.
chat_idle:
    mov rax, [pos]
    sub rax, [pf_base]
    mov rsi, [pf_prefix_n]
    sub rsi, rax
    jbe .nothing
    mov rdx, [pos]
    add rdx, rsi
    add rdx, PREFILL_SLACK
    cmp rdx, [ctx]
    ja .nothing
    lea rdi, [pf_prefix + rax * 4]
    xor edx, edx
    call prefill
    clc
    ret
.nothing:
    stc
    ret

; rdx = message length; the message sits at line_buf + USER_PREFIX.
; Runs one turn: prompt, generation, closing the turn in the cache. The turn
; starts at pf_base; whatever was fed since then is a prefix of its prompt.
chat_turn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rdi, [line_buf]
    mov dword [rdi], 'user'
    mov byte [rdi + 4], 10
    mov r13, rdx
    mov r12, [ids_buf]
    APPEND_SPECIAL sp_im_start
    mov rsi, [line_buf]
    lea rdx, [r13 + USER_PREFIX]
    call append_text
    APPEND_SPECIAL sp_im_end
    mov rsi, str_nl
    mov edx, 1
    call append_text
    APPEND_SPECIAL sp_im_start
    mov rsi, str_assistant
    mov edx, 10
    call append_text
    cmp byte [think_mode], 0
    jne .template_done
    APPEND_SPECIAL sp_think
    mov rsi, str_nl
    mov edx, 2
    call append_text
    APPEND_SPECIAL sp_end_think
    mov rsi, str_nl
    mov edx, 2
    call append_text
.template_done:
    mov rbx, [ids_buf]
    mov rbp, r12
    sub rbp, rbx
    shr rbp, 2

    mov rsi, str_opt_print_tokens
    call cmdline_flag
    jnc .no_print
    mov rsi, str_prompt_ids
    call puts
    xor r14d, r14d
.print_id:
    mov edi, [rbx + r14 * 4]
    call put_dec
    mov al, ' '
    call putc
    inc r14
    cmp r14, rbp
    jb .print_id
    call put_newline
.no_print:

    mov rax, [pf_base]
    add rax, rbp
    add rax, 3
    cmp rax, [ctx]
    jbe .feed
    mov rax, [pf_base]
    mov [pos], rax
    mov rsi, str_context_full
    call puts
    jmp .out
.feed:
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_start], rax
    mov rax, [pos]
    sub rax, [pf_base]
    mov [pf_ahead], rax
    lea rdi, [rbx + rax * 4]
    mov rsi, rbp
    sub rsi, rax
    mov edx, 1
    call prefill

    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_prefilled], rax
    xor r13d, r13d
.generate:
    mov rdi, [logits]
    mov rsi, [vocab]
    call argmax
    mov rbx, rax
    cmp rax, [sp_im_end]
    je .stopped
    cmp rax, [sp_endoftext]
    je .stopped
    mov rdi, rbx
    call put_token
    inc r13
    mov rdi, rbx
    mov esi, 1
    call forward
    cmp r13, [max_new]
    jae .stopped
    mov rax, [pos]
    add rax, 2
    cmp rax, [ctx]
    jb .generate
.stopped:
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [t_decoded], rax
    mov rdi, [sp_im_end]
    xor esi, esi
    call forward
    mov rsi, str_nl
    mov edx, 1
    mov r12, [ids_buf]
    call append_text
    mov rbx, [ids_buf]
    mov edi, [rbx]
    xor esi, esi
    call forward
    call put_newline
    mov al, '['
    call putc
    mov rdi, r13
    call put_dec
    mov rsi, str_tokens_stat
    call puts
    mov rdi, rbp
    sub rdi, [pf_ahead]
    mov rsi, [t_prefilled]
    sub rsi, [t_start]
    call put_rate
    mov rsi, str_prefill_stat
    call puts
    mov rdi, [pf_ahead]
    test rdi, rdi
    jz .no_ahead
    call put_dec
    mov rsi, str_ahead_stat
    call puts
.no_ahead:
    mov rdi, r13
    mov rsi, [t_decoded]
    sub rsi, [t_prefilled]
    call put_rate
    mov rsi, str_decode_stat
    call puts
    mov rdi, [pos]
    call put_dec
    mov al, '/'
    call putc
    mov rdi, [ctx]
    call put_dec
    mov rsi, str_stat_end
    call puts
.out:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Single turn from prompt= (the rest of the command line), then exit.
chat_prompt:
    mov rsi, rax
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
    mov rdx, [pos]
    mov [pf_base], rdx
    xor edx, edx
.copy:
    mov al, [rsi + rdx]
    test al, al
    jz .copied
    cmp rdx, LINE_MAX
    jae .copied
    mov [rdi + rdx], al
    inc rdx
    jmp .copy
.copied:
    call chat_turn
    xor edi, edi
    jmp qemu_exit

; rsi = command word. ZF set when the line (line_buf + USER_PREFIX, rbx bytes)
; is exactly it.
line_is:
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
    xor ecx, ecx
.loop:
    mov al, [rsi + rcx]
    test al, al
    jz .end
    cmp rcx, rbx
    jae .differ
    cmp al, [rdi + rcx]
    jne .differ
    inc rcx
    jmp .loop
.end:
    cmp rcx, rbx
    ret
.differ:
    or eax, 1
    ret

chat_loop:
    push rbx
    mov rsi, str_chat_hello
    call puts
    mov rax, [pos]
    mov [pf_base], rax
.prompt:
    mov rsi, str_prompt
    call puts
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
    mov esi, LINE_MAX
    mov rdx, chat_idle
    call read_line
    mov rbx, rax
    test rbx, rbx
    jz .prompt
    mov rdi, [line_buf]
    cmp byte [rdi + USER_PREFIX], '/'
    jne .say
    mov rsi, str_cmd_clear
    call line_is
    jne .not_clear
    mov qword [pos], 0
    mov qword [pf_base], 0
    mov rsi, str_cleared
    call puts
    jmp .prompt
.not_clear:
    mov rsi, str_cmd_think
    call line_is
    jne .not_think
    mov byte [think_mode], 1
    mov rsi, str_thinking_on
    call puts
    jmp .prompt
.not_think:
    mov rsi, str_cmd_nothink
    call line_is
    jne .not_nothink
    mov byte [think_mode], 0
    mov rsi, str_thinking_off
    call puts
    jmp .prompt
.not_nothink:
    mov rsi, str_cmd_halt
    call line_is
    jne .not_halt
    mov rsi, str_bye
    call puts
    xor edi, edi
    jmp qemu_exit
.not_halt:
    mov rsi, str_help
    call puts
    jmp .prompt
.say:
    mov rdx, rbx
    call chat_turn
    mov rax, [pos]
    mov [pf_base], rax
    jmp .prompt

str_opt_think:        db "think", 0
str_opt_print_tokens: db "print_tokens", 0
str_opt_prompt:       db "prompt="
str_opt_prompt_end:   db 0
str_nl:               db 10, 10
str_assistant:        db "assistant", 10
str_user:             db "user", 10
str_prompt_ids:       db "prompt ids: ", 0
str_context_full:     db "context full: /clear starts over", 10, 0
str_tokens_stat:      db " tokens, ", 0
str_prefill_stat:     db " tok/s prefill, ", 0
str_ahead_stat:       db " typed ahead, ", 0
str_decode_stat:      db " tok/s decode, context ", 0
str_stat_end:         db "]", 10, 0
str_chat_hello:       db "chat with the model; /help lists the commands", 10, 0
str_prompt:           db "> ", 0
str_cmd_clear:        db "/clear", 0
str_cmd_think:        db "/think", 0
str_cmd_nothink:      db "/nothink", 0
str_cmd_halt:         db "/halt", 0
str_cleared:          db "context cleared", 10, 0
str_thinking_on:      db "thinking on", 10, 0
str_thinking_off:     db "thinking off", 10, 0
str_bye:              db "bye", 10, 0
str_help:             db "/clear    forget the conversation", 10
                      db "/think    let the model think before it answers", 10
                      db "/nothink  answer directly (default)", 10
                      db "/halt     power off", 10, 0
