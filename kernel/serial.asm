; COM1 at 115200 8N1, polled. Switching the FIFO on empties the receiver, and
; QEMU refills it the moment a byte is read, so when input is already waiting
; at boot the FIFO stays off rather than lose a byte.

COM1 equ 0x3F8
SERIAL_FIFO_DEPTH equ 16

serial_init:
    mov byte [serial_tx_depth], 1
    mov byte [serial_tx_room], 0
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
    mov dx, COM1 + 4
    mov al, 0x03
    out dx, al
    mov dx, COM1 + 2
    in al, dx
    and al, 0xC0
    cmp al, 0xC0
    je .fifo
    mov dx, COM1 + 5
    in al, dx
    test al, 1
    jnz .done
.fifo:
    mov dx, COM1 + 2
    mov al, 0xC1
    out dx, al
    in al, dx
    and al, 0xC0
    cmp al, 0xC0
    mov al, 1
    jne .depth
    mov al, SERIAL_FIFO_DEPTH
.depth:
    mov [serial_tx_depth], al
.done:
    ret

; al = byte. Preserves every register but flags. Waits for THRE only once
; the bytes written since it was last seen fill the transmit FIFO.
serial_putc:
    cmp byte [serial_present], 0
    je .done
    push rdx
    push rax
    cmp byte [serial_tx_room], 0
    jne .send
    mov dx, COM1 + 5
.wait:
    in al, dx
    test al, 0x20
    jz .wait
    mov al, [serial_tx_depth]
    mov [serial_tx_room], al
.send:
    dec byte [serial_tx_room]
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
