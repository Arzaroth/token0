; Output to COM1 and the screen at once: the 80x25 VGA text buffer, or the
; framebuffer console when the loader set a graphics mode.

VGA_BASE    equ 0xB8000
VGA_COLS    equ 80
VGA_ROWS    equ 25

vga_clear:
    mov rdi, VGA_BASE
    mov ax, 0x0720
    mov ecx, VGA_COLS * VGA_ROWS
    rep stosw
    mov qword [vga_pos], 0
    jmp vga_cursor

vga_cursor:
    push rax
    push rdx
    push rbx
    mov rbx, [vga_pos]
    mov dx, 0x3D4
    mov al, 0x0F
    out dx, al
    inc dx
    mov al, bl
    out dx, al
    dec dx
    mov al, 0x0E
    out dx, al
    inc dx
    mov al, bh
    out dx, al
    pop rbx
    pop rdx
    pop rax
    ret

; al = byte. UTF-8 continuation bytes are dropped, other high bytes become '?'.
vga_putc:
    push rax
    push rdx
    push rcx
    push rdi
    push rsi
    cmp al, 10
    je .newline
    cmp al, 13
    je .done
    cmp al, 8
    je .backspace
    cmp al, 0x80
    jb .print
    cmp al, 0xC0
    jb .done
    mov al, '?'
.print:
    mov rcx, [vga_pos]
    mov ah, [vga_attr]
    mov [VGA_BASE + rcx * 2], ax
    inc rcx
    mov [vga_pos], rcx
    jmp .scroll
.backspace:
    mov rcx, [vga_pos]
    test rcx, rcx
    jz .done
    dec rcx
    mov word [VGA_BASE + rcx * 2], 0x0720
    mov [vga_pos], rcx
    jmp .done
.newline:
    mov rax, [vga_pos]
    xor edx, edx
    mov ecx, VGA_COLS
    div rcx
    inc rax
    imul rax, VGA_COLS
    mov [vga_pos], rax
.scroll:
    cmp qword [vga_pos], VGA_COLS * VGA_ROWS
    jb .done
    mov rsi, VGA_BASE + VGA_COLS * 2
    mov rdi, VGA_BASE
    mov ecx, VGA_COLS * (VGA_ROWS - 1)
    rep movsw
    mov ax, 0x0720
    mov ecx, VGA_COLS
    rep stosw
    sub qword [vga_pos], VGA_COLS
.done:
    call vga_cursor
    pop rsi
    pop rdi
    pop rcx
    pop rdx
    pop rax
    ret

; al = byte to both outputs. Preserves registers.
putc:
    cmp al, 10
    jne .raw
    push rax
    mov al, 13
    call serial_putc
    pop rax
.raw:
    call serial_putc
    jmp screen_putc

; al = byte to the screen alone. Preserves registers.
screen_putc:
    cmp qword [fb_base], 0
    jne fb_putc
    jmp vga_putc

; rsi = NUL-terminated string.
puts:
    push rax
    push rsi
.loop:
    lodsb
    test al, al
    jz .done
    call putc
    jmp .loop
.done:
    pop rsi
    pop rax
    ret

; rsi = bytes, rcx = length.
put_bytes:
    push rax
    push rsi
    push rcx
    test rcx, rcx
    jz .done
.loop:
    lodsb
    call putc
    dec rcx
    jnz .loop
.done:
    pop rcx
    pop rsi
    pop rax
    ret

put_newline:
    push rax
    mov al, 10
    call putc
    pop rax
    ret

; rdi = value, printed as 16 hex digits.
put_hex:
    push rax
    push rcx
    push rdi
    mov ecx, 16
.loop:
    rol rdi, 4
    mov eax, edi
    and eax, 15
    mov al, [hex_digits + rax]
    call putc
    loop .loop
    pop rdi
    pop rcx
    pop rax
    ret

; rdi = unsigned value, printed in decimal.
put_dec:
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    mov rax, rdi
    lea rsi, [num_buf + 24]
    mov byte [rsi], 0
    mov ecx, 10
.loop:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .loop
    call puts
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
    ret

hex_digits: db "0123456789abcdef"
