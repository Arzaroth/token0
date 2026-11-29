; Multiboot command line: "key=value" words and bare flags. kmain copies it
; into the kernel and cuts it at prompt=, so a prompt's words are never
; taken for options.

CMDLINE_MAX     equ 4096

; rsi = NUL-terminated key, including '=' for valued options.
; Returns rax = address right after the key, or 0. Matches at word starts only.
cmdline_value:
    mov rdi, [cmdline]
    test rdi, rdi
    jz .no
    mov r8, rdi
.start:
    cmp rdi, r8
    je .try
    cmp byte [rdi - 1], ' '
    jne .advance
.try:
    mov rcx, rsi
    mov rdx, rdi
.cmp:
    mov al, [rcx]
    test al, al
    jz .yes
    cmp al, [rdx]
    jne .advance
    inc rcx
    inc rdx
    jmp .cmp
.advance:
    cmp byte [rdi], 0
    je .no
    inc rdi
    jmp .start
.yes:
    mov rax, rdx
    ret
.no:
    xor eax, eax
    ret

; rsi = NUL-terminated flag. CF set when the command line has it as a word.
cmdline_flag:
    call cmdline_value
    test rax, rax
    jz .no
    mov al, [rax]
    test al, al
    jz .yes
    cmp al, ' '
    je .yes
.no:
    clc
    ret
.yes:
    stc
    ret

; rsi = text. Returns rax = decimal value, rsi past the digits.
parse_u64:
    xor eax, eax
.loop:
    movzx ecx, byte [rsi]
    sub ecx, '0'
    cmp ecx, 9
    ja .done
    imul rax, rax, 10
    add rax, rcx
    inc rsi
    jmp .loop
.done:
    ret
