; PS/2 keyboard, polled, scancode set 1 (what the 8042 translates to).

PS2_DATA        equ 0x60
PS2_STATUS      equ 0x64
KEY_QUIET_HZ    equ 50

; Returns rax = the TSC. Clobbers rdx.
read_tsc:
    rdtsc
    shl rdx, 32
    or rax, rdx
    ret

; Returns eax = ASCII byte, or -1 when no key was pressed.
ps2_poll:
    in al, PS2_STATUS
    test al, 1
    jz .none
    test al, 0x20
    jnz .discard
    in al, PS2_DATA
    cmp al, 0xE0
    je .extended
    cmp byte [ps2_e0], 0
    jne .after_e0
    movzx ecx, al
    and ecx, 0x7F
    test al, 0x80
    jnz .release
    cmp ecx, 0x2A
    je .shift_down
    cmp ecx, 0x36
    je .shift_down
    cmp ecx, 0x39
    ja .none
    mov rdx, keymap
    cmp byte [ps2_shift], 0
    je .lookup
    mov rdx, keymap_shift
.lookup:
    movzx eax, byte [rdx + rcx]
    test eax, eax
    jz .none
    ret
.release:
    cmp ecx, 0x2A
    je .shift_up
    cmp ecx, 0x36
    jne .none
.shift_up:
    mov byte [ps2_shift], 0
    jmp .none
.shift_down:
    mov byte [ps2_shift], 1
    jmp .none
.extended:
    mov byte [ps2_e0], 1
    jmp .none
.after_e0:
    mov byte [ps2_e0], 0
    jmp .none
.discard:
    in al, PS2_DATA
.none:
    mov eax, -1
    ret

keymap:
    db 0, 27, "1234567890-=", 8, 9, "qwertyuiop[]", 10, 0
    db "asdfghjkl;'`", 0, "\zxcvbnm,./", 0, "*", 0, " "
keymap_shift:
    db 0, 27, "!@#$%^&*()_+", 8, 9, "QWERTYUIOP{}", 10, 0
    db 'ASDFGHJKL:"~', 0, "|ZXCVBNM<>?", 0, "*", 0, " "

; rdi = buffer, rsi = capacity, rdx = idle function or 0. Reads one line from
; COM1 or the keyboard, echoing it. CR, LF and CRLF all end a line. While no
; key has come for KEY_QUIET_HZ-th of a second it calls idle(buffer, length so
; far), which returns CF clear when it did some work: COM1 holds 16 bytes at
; most (one with its FIFO off), so a forward pass must not start while bytes
; stream in.
; It warms the model when idle has nothing to do.
; line_low keeps the shortest the line has been since idle last reset it.
; Returns rax = length.
read_line:
    push rbx
    push r12
    push r13
    push r14
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    xor ebx, ebx
    mov [line_low], rbx
    mov rax, [tsc_hz]
    xor edx, edx
    mov ecx, KEY_QUIET_HZ
    div rcx
    mov [key_quiet], rax
    call read_tsc
    mov [key_tsc], rax
    call warm_begin
.poll:
    call serial_poll
    cmp eax, -1
    jne .got
    call ps2_poll
    cmp eax, -1
    jne .got
    test r14, r14
    jz .warm
    call read_tsc
    sub rax, [key_tsc]
    cmp rax, [key_quiet]
    jb .warm
    mov byte [warm_on], 0
    mov rdi, r12
    mov rsi, rbx
    call r14
    mov byte [warm_on], 1
    jnc .poll
.warm:
    call warm_step
    jnc .poll
    pause
    jmp .poll
.got:
    mov ecx, eax
    call read_tsc
    mov [key_tsc], rax
    mov eax, ecx
    cmp al, 10
    jne .not_lf
    cmp byte [last_cr], 0
    mov byte [last_cr], 0
    jne .poll
    jmp .enter
.not_lf:
    mov byte [last_cr], 0
    cmp al, 13
    jne .not_cr
    mov byte [last_cr], 1
.enter:
    mov byte [warm_on], 0
    call put_newline
    mov rax, rbx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.not_cr:
    cmp al, 8
    je .backspace
    cmp al, 0x7F
    je .backspace
    cmp al, 9
    je .store
    cmp al, 32
    jb .poll
.store:
    cmp rbx, r13
    jae .poll
    mov [r12 + rbx], al
    inc rbx
    call serial_putc
    call screen_putc
    jmp .poll
.backspace:
    test rbx, rbx
    jz .poll
.drop:
    dec rbx
    jz .erased
    mov al, [r12 + rbx]
    and al, 0xC0
    cmp al, 0x80
    je .drop
.erased:
    cmp rbx, [line_low]
    jae .echo_erase
    mov [line_low], rbx
.echo_erase:
    mov al, 8
    call serial_putc
    mov al, ' '
    call serial_putc
    mov al, 8
    call serial_putc
    call screen_putc
    jmp .poll
