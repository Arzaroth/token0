; Multiboot2 boot information rewritten into the Multiboot1 layout the rest
; of the kernel reads, plus a copy of the RSDP the loader hands over.

MB2_BOOT_MAGIC  equ 0x36D76289
MB2_TAG_END     equ 0
MB2_TAG_CMDLINE equ 1
MB2_TAG_MODULE  equ 3
MB2_TAG_MEMINFO equ 4
MB2_TAG_MMAP    equ 6
MB2_TAG_FB      equ 8
MB2_TAG_RSDP_V1 equ 14
MB2_TAG_RSDP_V2 equ 15
MB1_INFO_SIZE   equ 120
MB1_MMAP_ENTRY  equ 24
MB1_MMAP_MAX    equ 256
RSDP_V2_LEN     equ 36

multiboot2_adopt:
    cmp dword [mb_magic], MB2_BOOT_MAGIC
    jne .done
    push rbx
    push r12
    mov ebx, [mb_info]
    mov r12d, [rbx]
    add r12, rbx
    add rbx, 8
.tag:
    lea rax, [rbx + 8]
    cmp rax, r12
    ja .end
    mov eax, [rbx]
    cmp eax, MB2_TAG_END
    je .end
    cmp eax, MB2_TAG_CMDLINE
    je .cmdline
    cmp eax, MB2_TAG_MODULE
    je .module
    cmp eax, MB2_TAG_MEMINFO
    je .meminfo
    cmp eax, MB2_TAG_MMAP
    je .mmap
    cmp eax, MB2_TAG_FB
    je .fb
    cmp eax, MB2_TAG_RSDP_V2
    je .rsdp_v2
    cmp eax, MB2_TAG_RSDP_V1
    je .rsdp_v1
.next:
    mov eax, [rbx + 4]
    add eax, 7
    and eax, ~7
    jz .end
    add rbx, rax
    jmp .tag

.cmdline:
    lea rax, [rbx + 8]
    mov [mb1_info + 16], eax
    or dword [mb1_info], 1 << 2
    jmp .next

.module:
    cmp dword [mb1_info + 20], 0
    jne .next
    mov eax, [rbx + 8]
    mov [mb1_module], eax
    mov eax, [rbx + 12]
    mov [mb1_module + 4], eax
    lea rax, [rbx + 16]
    mov [mb1_module + 8], eax
    mov dword [mb1_info + 20], 1
    mov dword [mb1_info + 24], mb1_module
    or dword [mb1_info], 1 << 3
    jmp .next

.meminfo:
    mov eax, [rbx + 8]
    mov [mb1_info + 4], eax
    mov eax, [rbx + 12]
    mov [mb1_info + 8], eax
    or dword [mb1_info], 1 << 0
    jmp .next

.mmap:
    mov r8d, [rbx + 8]
    test r8d, r8d
    jz .next
    lea rsi, [rbx + 16]
    mov r9d, [rbx + 4]
    add r9, rbx
    mov rdi, mb1_mmap
    mov ecx, MB1_MMAP_MAX
.mmap_entry:
    lea rax, [rsi + 20]
    cmp rax, r9
    ja .mmap_done
    mov dword [rdi], MB1_MMAP_ENTRY - 4
    mov rax, [rsi]
    mov [rdi + 4], rax
    mov rax, [rsi + 8]
    mov [rdi + 12], rax
    mov eax, [rsi + 16]
    mov [rdi + 20], eax
    add rdi, MB1_MMAP_ENTRY
    add rsi, r8
    dec ecx
    jnz .mmap_entry
.mmap_done:
    sub rdi, mb1_mmap
    mov [mb1_info + 44], edi
    mov dword [mb1_info + 48], mb1_mmap
    or dword [mb1_info], 1 << 6
    jmp .next

.fb:
    mov rax, [rbx + 8]
    mov [mb1_info + 88], rax
    mov eax, [rbx + 16]
    mov [mb1_info + 96], eax
    mov eax, [rbx + 20]
    mov [mb1_info + 100], eax
    mov eax, [rbx + 24]
    mov [mb1_info + 104], eax
    mov ax, [rbx + 28]
    mov [mb1_info + 108], ax
    mov eax, [rbx + 32]
    mov [mb1_info + 112], eax
    mov ax, [rbx + 36]
    mov [mb1_info + 116], ax
    or dword [mb1_info], 1 << 12
    jmp .next

.rsdp_v2:
    mov ecx, RSDP_V2_LEN
    jmp .rsdp
.rsdp_v1:
    cmp byte [mb_rsdp + 15], 2
    jae .next
    mov ecx, RSDP_V1_LEN
.rsdp:
    mov eax, [rbx + 4]
    sub eax, 8
    cmp ecx, eax
    jbe .copy
    mov ecx, eax
.copy:
    lea rsi, [rbx + 8]
    mov rdi, mb_rsdp
    rep movsb
    jmp .next

.end:
    mov dword [mb_info], mb1_info
    mov dword [mb_magic], MB_BOOT_MAGIC
    pop r12
    pop rbx
.done:
    ret
