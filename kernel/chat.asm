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
    mov rdi, (LINE_MAX + 64) * 4
    call alloc
    mov [pf_ids], rax
    mov rdi, (LINE_MAX + 1) * 16
    call alloc
    mov [pf_marks], rax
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

; Typing ahead: while a line is typed, the next turn's prompt is fed into the
; cache from pf_base as far as it is known. pf_ids holds its ids, pf_queued of
; them known so far; pf_marks holds (line bytes covered, ids that cover them)
; pairs, the first one being the opening <|im_start|>user\n before any byte.
; A piece of the line is known once it is a pretoken that ends before the end
; of the line: pretoken_end only looks forward, so typing more cannot change
; it.

; Starts the next turn at pos with only its opening tokens known.
pf_reset:
    mov rax, [pos]
    mov [pf_base], rax
    mov rdi, [pf_ids]
    mov rax, [sp_im_start]
    mov [rdi], eax
    add rdi, 4
    mov rsi, str_user
    mov edx, USER_PREFIX
    call encode
    inc rax
    mov [pf_queued], rax
    mov rdx, [pf_marks]
    mov qword [rdx], 0
    mov [rdx + 8], rax
    mov qword [pf_n_marks], 1
    ret

; rdi = line, rsi = its length. Forgets the pieces the line no longer
; vouches for: erased since the last call (line_low), now at the very end, or
; any piece of a command. Rolls pos back to the last piece still known.
pf_sync:
    mov rcx, [line_low]
    cmp rcx, rsi
    jbe .low
    mov rcx, rsi
.low:
    mov [line_low], rsi
    xor r8d, r8d
    test rsi, rsi
    jz .marks
    cmp byte [rdi], '/'
    sete r8b
.marks:
    mov rdx, [pf_marks]
    mov rax, [pf_n_marks]
.pop:
    cmp rax, 1
    je .settled
    mov r9, rax
    shl r9, 4
    mov r9, [rdx + r9 - 16]
    test r8d, r8d
    jnz .drop
    cmp r9, rcx
    ja .drop
    cmp r9, rsi
    jb .settled
.drop:
    dec rax
    jmp .pop
.settled:
    mov [pf_n_marks], rax
    shl rax, 4
    mov rax, [rdx + rax - 8]
    mov [pf_queued], rax
    add rax, [pf_base]
    cmp rax, [pos]
    jae .done
    mov [pos], rax
.done:
    ret

; read_line's idle function for the chat: rdi = line, rsi = its length.
; Encodes every piece now known, then feeds up to prefill_max known ids as one
; batch. CF set when there was nothing to do.
chat_idle:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12, rdi
    mov r13, rsi
    call pf_sync
    xor r14d, r14d
    test r13, r13
    jz .feed
    cmp byte [r12], '/'
    je .feed
.next_piece:
    mov rax, [pf_n_marks]
    shl rax, 4
    add rax, [pf_marks]
    mov rbx, [rax - 16]
    cmp rbx, r13
    jae .feed
    mov rdi, rbx
    call pretoken_end
    cmp rax, r13
    jae .feed
    mov rbp, rax
    lea rsi, [r12 + rbx]
    mov rdx, rbp
    sub rdx, rbx
    mov rdi, [pf_queued]
    shl rdi, 2
    add rdi, [pf_ids]
    call encode
    add rax, [pf_queued]
    mov [pf_queued], rax
    mov rdx, [pf_n_marks]
    mov rcx, rdx
    shl rcx, 4
    add rcx, [pf_marks]
    mov [rcx], rbp
    mov [rcx + 8], rax
    inc rdx
    mov [pf_n_marks], rdx
    mov r14d, 1
    jmp .next_piece
.feed:
    mov rax, [pos]
    sub rax, [pf_base]
    mov rsi, [pf_queued]
    sub rsi, rax
    jbe .done
    cmp rsi, [prefill_max]
    jbe .sized
    mov rsi, [prefill_max]
.sized:
    mov rdx, [pos]
    add rdx, rsi
    add rdx, PREFILL_SLACK
    cmp rdx, [ctx]
    ja .done
    mov rdi, [pf_ids]
    lea rdi, [rdi + rax * 4]
    xor edx, edx
    call forward_batch
    mov r14d, 1
.done:
    cmp r14d, 1
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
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
    mov rax, [pos]
    sub rax, [pf_base]
    mov [pf_ahead], rax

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
    cmp qword [pf_ahead], 0
    je .no_print
    mov rsi, str_ahead_ids
    call puts
    xor r14d, r14d
.print_ahead:
    mov rax, [pf_ids]
    mov edi, [rax + r14 * 4]
    call put_dec
    mov al, ' '
    call putc
    inc r14
    cmp r14, [pf_ahead]
    jb .print_ahead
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
    mov rax, [pf_ahead]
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
    push rax
    call pf_reset
    pop rsi
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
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
    call pf_reset
.prompt:
    mov rsi, str_prompt
    call puts
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
    mov esi, LINE_MAX
    mov rdx, chat_idle
    call read_line
    mov rbx, rax
    mov rdi, [line_buf]
    add rdi, USER_PREFIX
    mov rsi, rbx
    call pf_sync
    test rbx, rbx
    jz .prompt
    mov rdi, [line_buf]
    cmp byte [rdi + USER_PREFIX], '/'
    jne .say
    mov rsi, str_cmd_clear
    call line_is
    jne .not_clear
    mov qword [pos], 0
    call pf_reset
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
    call pf_reset
    jmp .prompt

str_opt_think:        db "think", 0
str_opt_print_tokens: db "print_tokens", 0
str_opt_prompt:       db "prompt="
str_opt_prompt_end:   db 0
str_nl:               db 10, 10
str_assistant:        db "assistant", 10
str_user:             db "user", 10
str_prompt_ids:       db "prompt ids: ", 0
str_ahead_ids:        db "ahead ids: ", 0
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
