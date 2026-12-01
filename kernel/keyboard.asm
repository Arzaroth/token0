; PS/2 keyboard, polled, scancode set 1 (what the 8042 translates to).

PS2_DATA        equ 0x60
PS2_STATUS      equ 0x64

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

; rdi = buffer, rsi = capacity. Reads one line from COM1 or the keyboard,
; echoing it. CR, LF and CRLF all end a line. Returns rax = length.
read_line:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov r13, rsi
    xor ebx, ebx
    call warm_begin
.poll:
    call serial_poll
    cmp eax, -1
    jne .got
    call ps2_poll
    cmp eax, -1
    jne .got
    call warm_step
    jnc .poll
    pause
    jmp .poll
.got:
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
    mov al, 8
    call serial_putc
    mov al, ' '
    call serial_putc
    mov al, 8
    call serial_putc
    call screen_putc
    jmp .poll
