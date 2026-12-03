; The ACPI MADT, read only to learn how many cores the start-up should wait
; for. The cores are still found by broadcast INIT-SIPI.

EBDA_SEG_PTR    equ 0x40E
EBDA_LOW        equ 0x80000
EBDA_HIGH       equ 0xA0000
BIOS_AREA       equ 0xE0000
BIOS_AREA_END   equ 0x100000
RSDP_V1_LEN     equ 20
SDT_HEADER      equ 36
SDT_MAX         equ 1 << 20
MADT_ENTRIES    equ 44
MADT_LAPIC      equ 0
MADT_X2APIC     equ 9

; Returns rax = processors the MADT lists as enabled, 0 without a MADT.
madt_cpus:
    push rbx
    push r12
    push r13
    call rsdp_find
    test rax, rax
    jz .none
    mov rbx, rax
    mov r13d, 4
    mov eax, [rbx + 16]
    cmp byte [rbx + 15], 2
    jb .root
    mov rdx, [rbx + 24]
    test rdx, rdx
    jz .root
    mov rax, rdx
    mov r13d, 8
.root:
    mov rdi, rax
    call sdt_valid
    jc .none
    lea r12, [rdi + SDT_HEADER]
    mov ebx, [rdi + 4]
    add rbx, rdi
.entry:
    lea rax, [r12 + r13]
    cmp rax, rbx
    ja .none
    mov edi, [r12]
    cmp r13d, 8
    jne .addr
    mov rdi, [r12]
.addr:
    add r12, r13
    call sdt_valid
    jc .entry
    cmp dword [rdi], 'APIC'
    jne .entry
    call madt_count
    jmp .done
.none:
    xor eax, eax
.done:
    pop r13
    pop r12
    pop rbx
    ret

; rdi = MADT. Returns rax = enabled processors, counted as Linux's
; acpi_parse_x2apic() does: invalid IDs are skipped, and so are x2APIC
; entries below ID 0xFF when the table also has local APIC entries, since
; some firmware lists those processors twice.
madt_count:
    mov edx, [rdi + 4]
    add rdx, rdi
    lea rsi, [rdi + MADT_ENTRIES]
    xor eax, eax
    xor r8d, r8d
    xor r9d, r9d
    xor r10d, r10d
.entry:
    lea rcx, [rsi + 2]
    cmp rcx, rdx
    ja .done
    movzx ecx, byte [rsi + 1]
    cmp ecx, 2
    jb .done
    add rcx, rsi
    cmp rcx, rdx
    ja .done
    cmp byte [rsi], MADT_LAPIC
    jne .x2apic
    cmp byte [rsi + 1], 8
    jb .next
    cmp byte [rsi + 3], 0xFF
    je .next
    mov r10d, 1
    test byte [rsi + 4], 1
    jz .next
    inc eax
    jmp .next
.x2apic:
    cmp byte [rsi], MADT_X2APIC
    jne .next
    cmp byte [rsi + 1], 16
    jb .next
    cmp dword [rsi + 4], 0xFFFFFFFF
    je .next
    test byte [rsi + 8], 1
    jz .next
    cmp dword [rsi + 4], 0xFF
    jb .low
    inc r8d
    jmp .next
.low:
    inc r9d
.next:
    mov rsi, rcx
    jmp .entry
.done:
    add eax, r8d
    test r10d, r10d
    jnz .counted
    add eax, r9d
.counted:
    ret

; rdi = table. Sets CF unless it lies in mapped memory, has a sane length
; and sums to zero. Preserves rdi.
sdt_valid:
    mov rax, MAPPED_LIMIT - SDT_MAX
    cmp rdi, rax
    jae .bad
    test rdi, rdi
    jz .bad
    mov ecx, [rdi + 4]
    cmp ecx, SDT_HEADER
    jb .bad
    cmp ecx, SDT_MAX
    ja .bad
    mov rsi, rdi
    jmp checksum
.bad:
    stc
    ret

; Returns rax = the RSDP the Multiboot2 loader handed over, else the one in
; the EBDA's first KiB or the BIOS area, or 0.
rsdp_find:
    mov esi, mb_rsdp
    lea edx, [rsi + 16]
    call rsdp_scan
    test rax, rax
    jnz .done
    movzx esi, word [EBDA_SEG_PTR]
    shl esi, 4
    cmp esi, EBDA_LOW
    jb .bios
    cmp esi, EBDA_HIGH - 1024
    ja .bios
    lea edx, [rsi + 1024]
    call rsdp_scan
    test rax, rax
    jnz .done
.bios:
    mov esi, BIOS_AREA
    mov edx, BIOS_AREA_END
    call rsdp_scan
.done:
    ret

; rsi = start, rdx = end, both 16-byte aligned. Returns rax = RSDP or 0.
rsdp_scan:
    mov r8, 'RSD PTR '
.next:
    cmp rsi, rdx
    jae .none
    cmp [rsi], r8
    jne .skip
    push rsi
    push rdx
    mov ecx, RSDP_V1_LEN
    call checksum
    pop rdx
    pop rsi
    jnc .found
.skip:
    add rsi, 16
    jmp .next
.found:
    mov rax, rsi
    ret
.none:
    xor eax, eax
    ret

; rsi = bytes, ecx = length. Clears CF when they sum to zero mod 256.
checksum:
    xor eax, eax
.add:
    add al, [rsi]
    inc rsi
    dec ecx
    jnz .add
    test al, al
    jnz .bad
    clc
    ret
.bad:
    stc
    ret
