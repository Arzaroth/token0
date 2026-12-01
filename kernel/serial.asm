; COM1 at 115200 8N1, polled. The FIFO stays off: switching it on empties it,
; losing what was typed (or piped) before the kernel started.

COM1 equ 0x3F8

serial_init:
    mov dx, COM1 + 7
    mov al, 0x5A
    out dx, al
    in al, dx
    cmp al, 0x5A
    sete [serial_present]
    jne .done
    mov dx, COM1 + 1
    xor al, al
    out dx, al
    mov dx, COM1 + 3
    mov al, 0x80
    out dx, al
    mov dx, COM1
    mov al, 1
    out dx, al
    mov dx, COM1 + 1
    xor al, al
    out dx, al
    mov dx, COM1 + 3
    mov al, 0x03
    out dx, al
    mov dx, COM1 + 2
    xor al, al
    out dx, al
    mov dx, COM1 + 4
    mov al, 0x03
    out dx, al
.done:
    ret

; al = byte. Preserves every register but flags.
serial_putc:
    cmp byte [serial_present], 0
    je .done
    push rdx
    push rax
    mov dx, COM1 + 5
.wait:
    in al, dx
    test al, 0x20
    jz .wait
    pop rax
    mov dx, COM1
    out dx, al
    pop rdx
.done:
    ret

; Returns eax = byte, or -1 when nothing is waiting.
serial_poll:
    cmp byte [serial_present], 0
    je .none
    mov dx, COM1 + 5
    in al, dx
    test al, 1
    jz .none
    mov dx, COM1
    in al, dx
    movzx eax, al
    ret
.none:
    mov eax, -1
    ret
