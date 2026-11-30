; 32-bit Multiboot entry, identity-mapped long mode on 2 MiB pages, IDT.

MAPPED_GIB      equ 64
PD_ENTRIES      equ MAPPED_GIB * 512
PG_HUGE         equ 0x83
PG_UNCACHED     equ 0x18
MMIO_FIRST_PDE  equ 3 * 512

CR0_PG          equ 1 << 31
CR0_MP          equ 1 << 1
CR0_EM          equ 1 << 2
CR4_PAE         equ 1 << 5
CR4_OSFXSR      equ 1 << 9
CR4_OSXMMEXCPT  equ 1 << 10
CR4_OSXSAVE     equ 1 << 18
EFER_MSR        equ 0xC0000080
EFER_LME        equ 1 << 8
PAT_MSR         equ 0x277
PAT_LOW         equ 0x00070106
PAT_HIGH        equ 0x00070406

SEL_CODE64      equ 0x08
SEL_DATA        equ 0x10
SEL_CODE32      equ 0x18

entry32:
    cli
    cld
    mov [mb_magic], eax
    mov [mb_info], ebx
    rdtsc
    mov [t_boot], eax
    mov [t_boot + 4], edx
    mov esp, stack_top

    mov edi, pml4
    xor eax, eax
    mov ecx, 2 * 4096 / 4
    rep stosd

    mov dword [pml4], pdpt + 3
    mov edi, pdpt
    mov eax, page_dirs + 3
    mov ecx, MAPPED_GIB
.pdpt_loop:
    mov [edi], eax
    add eax, 4096
    add edi, 8
    loop .pdpt_loop

    mov edi, page_dirs
    xor ecx, ecx
.pd_loop:
    mov eax, ecx
    shl eax, 21
    or eax, PG_HUGE
    cmp ecx, MMIO_FIRST_PDE
    jb .cached
    cmp ecx, 4 * 512
    jae .cached
    or eax, PG_UNCACHED
.cached:
    mov [edi], eax
    mov edx, ecx
    shr edx, 11
    mov [edi + 4], edx
    add edi, 8
    inc ecx
    cmp ecx, PD_ENTRIES
    jb .pd_loop

enter_long_mode:
    mov eax, cr0
    and eax, ~((1 << 30) | (1 << 29))
    mov cr0, eax
    lgdt [gdt_ptr]
    mov eax, cr4
    or eax, CR4_PAE
    mov cr4, eax
    mov eax, pml4
    mov cr3, eax
    mov ecx, EFER_MSR
    rdmsr
    or eax, EFER_LME
    wrmsr
    mov eax, cr0
    or eax, CR0_PG
    mov cr0, eax
    jmp SEL_CODE64:entry64

align 8
gdt:
    dq 0
    dq 0x00AF9A000000FFFF
    dq 0x00CF92000000FFFF
    dq 0x00CF9A000000FFFF
gdt_end:
gdt_ptr:
    dw gdt_end - gdt - 1
    dq gdt

bits 64

entry64:
    mov ax, SEL_DATA
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax
    mov rsp, stack_top
    call serial_init
    call cpu_check
    call cpu_enable_simd
    call cpu_set_pat
    call idt_init
    call kmain
.halt:
    cli
    hlt
    jmp .halt

; Every core runs this: x87, SSE and AVX state on, plus the AVX-512 state
; when the CPU has it (EVEX-encoded VNNI on ymm needs it).
cpu_enable_simd:
    mov rax, cr0
    and rax, ~CR0_EM
    or rax, CR0_MP
    mov cr0, rax
    mov rax, cr4
    or rax, CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE
    mov cr4, rax
    push rbx
    mov eax, 7
    xor ecx, ecx
    cpuid
    mov r8d, 7
    test ebx, 1 << 16
    jz .xcr0
    mov eax, 0xD
    xor ecx, ecx
    cpuid
    and eax, 0xE0
    or r8d, eax
.xcr0:
    pop rbx
    mov eax, r8d
    xor ecx, ecx
    xor edx, edx
    xsetbv
    fninit
    mov dword [rsp - 4], 0x1F80
    ldmxcsr [rsp - 4]
    ret

; Every core runs this: the PAT as at reset, but entry 1 (PWT alone) is
; write-combining instead of write-through, for the framebuffer.
cpu_set_pat:
    mov ecx, PAT_MSR
    mov eax, PAT_LOW
    mov edx, PAT_HIGH
    wrmsr
    ret

; ---------------------------------------------------------------- IDT

%macro EXC_STUB 1
exc_stub_%1:
%if (%1 = 8) || (%1 >= 10 && %1 <= 14) || (%1 = 17) || (%1 = 21) || (%1 = 29) || (%1 = 30)
%else
    push 0
%endif
    push %1
    jmp exc_common
%endmacro

%assign v 0
%rep 32
EXC_STUB v
%assign v v + 1
%endrep

exc_stub_table:
%assign v 0
%rep 32
    dq exc_stub_ %+ v
%assign v v + 1
%endrep

; Exceptions 0-31, the AP wake-up IPI, and spurious interrupts everywhere else.
idt_init:
    xor ecx, ecx
.loop:
    mov rax, spurious_isr
    cmp ecx, 32
    jae .not_exception
    mov rax, [exc_stub_table + rcx * 8]
.not_exception:
    cmp ecx, WAKE_VECTOR
    jne .gate
    mov rax, wake_isr
.gate:
    mov rdi, rcx
    shl rdi, 4
    add rdi, idt
    mov [rdi], ax
    mov word [rdi + 2], SEL_CODE64
    mov word [rdi + 4], 0x8E00
    shr rax, 16
    mov [rdi + 6], ax
    shr rax, 16
    mov [rdi + 8], eax
    mov dword [rdi + 12], 0
    inc ecx
    cmp ecx, 256
    jb .loop
    lidt [idt_ptr]
    ret

idt_ptr:
    dw 256 * 16 - 1
    dq idt

exc_common:
    mov rsi, str_exception
    call puts
    mov rdi, [rsp]
    call put_hex
    mov rsi, str_err
    call puts
    mov rdi, [rsp + 8]
    call put_hex
    mov rsi, str_rip
    call puts
    mov rdi, [rsp + 16]
    call put_hex
    mov rsi, str_cr2
    call puts
    mov rdi, cr2
    call put_hex
    call put_newline
    mov al, 0x7F
    out 0xF4, al
.dead:
    cli
    hlt
    jmp .dead

str_exception: db 10, "!! CPU exception ", 0
str_err:       db " err=", 0
str_rip:       db " rip=", 0
str_cr2:       db " cr2=", 0
