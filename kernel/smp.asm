; Every core: INIT-SIPI-SIPI through a real-mode trampoline, then a job loop.
; The BSP publishes a job by bumping job_gen; each worker runs its share and
; writes the generation into its own cache line of done_flags.

TRAMPOLINE      equ 0x8000
MAX_CPUS        equ 64
AP_STACK        equ 0x8000
LAPIC_BASE_MSR  equ 0x1B
APIC_ENABLE     equ 1 << 11
APIC_X2         equ 1 << 10
X2APIC_EOI      equ 0x80B
X2APIC_SVR      equ 0x80F
X2APIC_ICR      equ 0x830
CR0_PE_ET       equ 0x11
PIT_SPIN_LIMIT  equ 1 << 24
SETTLE_MS_MAX   equ 100
SETTLE_STABLE   equ 10
TSC_CAL_MS      equ 2
TSC_CAL_TRIES   equ 4
LAPIC_EOI       equ 0xB0
LAPIC_SVR       equ 0xF0
LAPIC_ICR_LO    equ 0x300
LAPIC_ICR_HI    equ 0x310
ICR_PENDING     equ 1 << 12
ICR_ALL_BUT_ME  equ 0xC4000
IPI_INIT        equ ICR_ALL_BUT_ME | 0x500
IPI_STARTUP     equ ICR_ALL_BUT_ME | 0x600 | (TRAMPOLINE >> 12)
WAKE_VECTOR     equ 0x40
SPURIOUS_VECTOR equ 0xFF
IPI_WAKE        equ ICR_ALL_BUT_ME | WAKE_VECTOR
SPINS_BEFORE_HLT equ 1 << 20
WARM_CHUNK      equ 1 << 16
PAGE_SIZE       equ 4096
PIT_HZ          equ 1193182

%define TR(x) (TRAMPOLINE + (x) - trampoline)

; ---------------------------------------------------------------- trampoline

bits 16
trampoline:
    cli
    cld
    xor ax, ax
    mov ds, ax
    o32 lgdt [TR(tramp_gdt_ptr)]
    mov eax, CR0_PE_ET
    mov cr0, eax
    jmp dword SEL_CODE32:TR(tramp32)
bits 32
tramp32:
    mov ax, SEL_DATA
    mov ds, ax
    mov es, ax
    mov ss, ax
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
    jmp SEL_CODE64:ap_entry64
align 4
tramp_gdt_ptr:
    dw gdt_end - gdt - 1
    dd gdt
trampoline_end:
bits 64

; ---------------------------------------------------------------- timing

; Starts PIT channel 2 counting down from 65536, wrapping, as a clock that
; pit_clock reads.
pit_start:
    in al, 0x61
    and al, 0xFC
    out 0x61, al
    mov al, 0xB0
    out 0x43, al
    xor eax, eax
    out 0x42, al
    out 0x42, al
    mov [pit_last], ax
    mov [pit_ticks], rax
    in al, 0x61
    or al, 1
    out 0x61, al
    ret

; Returns rax = PIT ticks since pit_start, rdx = the TSC when the count was
; latched. Must run at least every 54 ms to see every wrap; OUT2 (port 0x61
; bit 5) is set once 65536 ticks have passed, wraps seen or not.
pit_clock:
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov r8, rax
    mov al, 0x80
    out 0x43, al
    rdtsc
    shl rdx, 32
    or rax, rdx
    add r8, rax
    rcr r8, 1
    in al, 0x42
    mov cl, al
    in al, 0x42
    mov ch, al
    mov ax, [pit_last]
    mov [pit_last], cx
    sub ax, cx
    movzx eax, ax
    add rax, [pit_ticks]
    mov [pit_ticks], rax
    mov rdx, r8
    ret

; edi = PIT ticks. Busy-waits that long on the running clock, giving up
; after a bounded number of polls on boards where the 8254 is gated off.
pit_wait:
    mov r9, rdi
    add r9, [pit_ticks]
    mov r10d, PIT_SPIN_LIMIT
.wait:
    call pit_clock
    cmp rax, r9
    jae .done
    dec r10d
    jnz .wait
.done:
    ret

; ---------------------------------------------------------------- LAPIC

; esi = ICR low word. Sends it and waits until delivered.
lapic_send:
    cmp byte [x2apic], 0
    je .mmio
    mov ecx, X2APIC_ICR
    mov eax, esi
    xor edx, edx
    wrmsr
    ret
.mmio:
    mov rdx, [lapic]
    mov dword [rdx + LAPIC_ICR_HI], 0
    mov [rdx + LAPIC_ICR_LO], esi
.wait:
    pause
    test dword [rdx + LAPIC_ICR_LO], ICR_PENDING
    jnz .wait
    ret

; Software-enables this core's APIC, in x2APIC mode when the BSP uses it.
lapic_enable:
    cmp byte [x2apic], 0
    je .mmio
    mov ecx, LAPIC_BASE_MSR
    rdmsr
    or eax, APIC_ENABLE | APIC_X2
    wrmsr
    mov ecx, X2APIC_SVR
    mov eax, 0x100 | SPURIOUS_VECTOR
    xor edx, edx
    wrmsr
    ret
.mmio:
    mov rdx, [lapic]
    mov dword [rdx + LAPIC_SVR], 0x100 | SPURIOUS_VECTOR
    ret

wake_isr:
    push rax
    push rcx
    push rdx
    cmp byte [x2apic], 0
    je .mmio
    mov ecx, X2APIC_EOI
    xor eax, eax
    xor edx, edx
    wrmsr
    jmp .done
.mmio:
    mov rax, [lapic]
    mov dword [rax + LAPIC_EOI], 0
.done:
    pop rdx
    pop rcx
    pop rax
    iretq

spurious_isr:
    iretq

; ---------------------------------------------------------------- start-up

smp_init:
    push rbx
    mov qword [n_workers], 1
    mov ecx, LAPIC_BASE_MSR
    rdmsr
    or eax, APIC_ENABLE
    mov rsi, str_opt_x2apic
    push rax
    push rdx
    call cmdline_flag
    pop rdx
    pop rax
    jnc .mode
    mov r8d, eax
    mov eax, 1
    push rbx
    push rdx
    cpuid
    pop rdx
    pop rbx
    test ecx, 1 << 21
    mov eax, r8d
    jz .mode
    or eax, APIC_X2
.mode:
    mov ecx, LAPIC_BASE_MSR
    wrmsr
    test eax, APIC_X2
    setnz byte [x2apic]
    shl rdx, 32
    or rax, rdx
    and rax, ~0xFFF
    mov [lapic], rax
    call lapic_enable

    mov rdi, MAX_CPUS * AP_STACK
    call alloc
    mov [ap_stacks], rax
    mov rdi, MAX_CPUS * 64
    call alloc
    mov [done_flags], rax
    mov rdi, rax
    xor eax, eax
    mov ecx, MAX_CPUS * 64 / 8
    rep stosq

    mov rsi, trampoline
    mov rdi, TRAMPOLINE
    mov ecx, trampoline_end - trampoline
    rep movsb

    push rbp
    push r12
    push r13
    push r14
    push r15
    call expected_cpus
    mov r12, rax
    push rdx
    call pit_start
    call pit_clock
    mov rbp, rax
    mov r14, rdx
    call sipi_delays
    push rdx
    push rax
    mov esi, IPI_INIT
    call lapic_send
    pop rdi
    call pit_wait
    mov esi, IPI_STARTUP
    call lapic_send
    pop rdi
    call pit_wait
    mov esi, IPI_STARTUP
    call lapic_send
    mov ebx, SETTLE_MS_MAX
    xor r13d, r13d
    mov r15, [pit_ticks]
    add r15, PIT_HZ / 1000
    mov rsi, [ap_online]
    mov r9d, PIT_SPIN_LIMIT
.settle:
    call pit_clock
    mov rcx, [ap_online]
    test r12, r12
    jz .ms
    lea rdx, [rcx + 1]
    cmp rdx, r12
    jae .settled
.ms:
    dec r9d
    jz .settled
    cmp rax, r15
    jb .settle
    add r15, PIT_HZ / 1000
    cmp rcx, rsi
    mov rsi, rcx
    je .same
    xor r13d, r13d
    jmp .tick
.same:
    test r12, r12
    jz .count
    test rcx, rcx
    jz .tick
.count:
    inc r13d
    cmp r13, [rsp]
    jae .settled
.tick:
    dec ebx
    jnz .settle
.settled:
    mov ebx, TSC_CAL_TRIES
    lea rdi, [rbp + PIT_HZ * TSC_CAL_MS / 1000]
    sub rdi, [pit_ticks]
    jbe .calibrate
    call pit_wait
.calibrate:
    call pit_clock
    mov r15, rax
    mov r13, rdx
    in al, 0x61
    test al, 0x20
    jz .scale
    dec ebx
    jz .scale
    call pit_start
    call pit_clock
    mov rbp, rax
    mov r14, rdx
    mov edi, PIT_HZ * TSC_CAL_MS / 1000
    call pit_wait
    jmp .calibrate
.scale:
    mov rdx, r13
    mov rax, r15
    sub rax, rbp
    jnz .ticks
    inc eax
.ticks:
    mov rcx, rax
    mov rax, rdx
    sub rax, r14
    mov edx, PIT_HZ
    mul rdx
    div rcx
    mov [tsc_hz], rax
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp

    mov rax, [ap_online]
    inc rax
    mov [cpus], rax
    mov rbx, rax
    mov rsi, str_opt_threads
    call cmdline_value
    test rax, rax
    jz .threads
    mov rsi, rax
    call parse_u64
    test rax, rax
    jz .threads
    cmp rax, rbx
    jae .threads
    mov rbx, rax
.threads:
    mov [n_workers], rbx
    lock inc qword [workers_set]
    pop rbx
    ret

; Returns rax = how many cores to wait for (0: unknown), rdx = after how many
; 1 ms steps without a new core the wait may end anyway. A MADT count is
; exact and waited for in full; CPUID leaf 1's EBX[23:16] counts one package
; and is trusted only when HTT is set and it is above 1.
expected_cpus:
    call madt_cpus
    test rax, rax
    jz .cpuid
    cmp rax, MAX_CPUS
    jbe .madt
    mov eax, MAX_CPUS
.madt:
    mov edx, SETTLE_MS_MAX
    ret
.cpuid:
    push rbx
    mov eax, 1
    cpuid
    test edx, 1 << 28
    jz .unknown
    shr ebx, 16
    movzx eax, bl
    cmp eax, 1
    ja .known
.unknown:
    xor eax, eax
.known:
    mov edx, SETTLE_STABLE
    pop rbx
    ret

; Returns rax = PIT ticks from INIT to the first STARTUP, rdx = ticks between
; the two STARTUPs.
sipi_delays:
    push rbx
    xor eax, eax
    cpuid
    mov r8d, ebx
    mov eax, 1
    cpuid
    mov ecx, eax
    shr ecx, 8
    and ecx, 0xF
    cmp ecx, 0xF
    jne .family
    shr eax, 20
    movzx eax, al
    add ecx, eax
.family:
    cmp r8d, 'Genu'
    jne .amd
    cmp ecx, 6
    jae .modern
    jmp .legacy
.amd:
    cmp r8d, 'Auth'
    jne .hygon
    cmp ecx, 0xF
    jae .modern
    jmp .legacy
.hygon:
    cmp r8d, 'Hygo'
    jne .legacy
    cmp ecx, 0x18
    jae .modern
.legacy:
    mov eax, PIT_HZ / 100
    mov edx, PIT_HZ / 5000
    pop rbx
    ret
.modern:
    xor eax, eax
    mov edx, PIT_HZ / 50000
    pop rbx
    ret

; An AP arrives here in long mode on the kernel's page tables.
ap_entry64:
    mov ax, SEL_DATA
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov eax, 1
    lock xadd [ap_next_id], eax
    cmp eax, MAX_CPUS - 1
    jae .park
    mov r14d, eax
    lea rsp, [rax + 1]
    imul rsp, rsp, AP_STACK
    add rsp, [ap_stacks]
    call cpu_enable_simd
    call cpu_set_pat
    lidt [idt_ptr]
    call lapic_enable
    lock inc qword [ap_online]
.wait_set:
    pause
    cmp qword [workers_set], 0
    je .wait_set
    lea rax, [r14 + 1]
    cmp rax, [n_workers]
    jae .park
    xor r15d, r15d
.idle:
    xor ebx, ebx
.spin:
    mov rax, [job_gen]
    cmp rax, r15
    jne .run
    cmp byte [warm_on], 0
    je .pause
    call warm_step
    jnc .idle
.pause:
    pause
    inc ebx
    cmp ebx, SPINS_BEFORE_HLT
    jb .spin
    lock inc qword [sleepers]
    mov rax, [job_gen]
    cmp rax, r15
    jne .awake
    sti
    hlt
    cli
.awake:
    lock dec qword [sleepers]
    jmp .idle
.run:
    mov r15, rax
    lea rdi, [r14 + 1]
    mov rsi, [n_workers]
    call [job_fn]
    mov rax, r14
    shl rax, 6
    add rax, [done_flags]
    mov [rax], r15
    jmp .idle
.park:
    cli
    hlt
    jmp .park

; Starts warming the model while the BSP waits for input: wakes sleeping
; workers so they join in.
warm_begin:
    mov byte [warm_on], 1
    mov rax, [warm_next]
    cmp rax, [warm_end]
    jae .done
    cmp qword [sleepers], 0
    je .done
    mov esi, IPI_WAKE
    jmp lapic_send
.done:
    ret

; Reads one byte of every page in the next unclaimed chunk of the model, so
; the hypervisor maps it before inference needs it. CF set when nothing was
; left. Clobbers rax, rcx, rdx.
warm_step:
    mov rdx, [warm_end]
    cmp [warm_next], rdx
    jae .none
    mov eax, WARM_CHUNK
    lock xadd [warm_next], rax
    cmp rax, rdx
    jae .none
    lea rcx, [rax + WARM_CHUNK]
    cmp rcx, rdx
    jbe .touch
    mov rcx, rdx
.touch:
    mov dl, [rax]
    add rax, PAGE_SIZE
    cmp rax, rcx
    jb .touch
    clc
    ret
.none:
    stc
    ret

; rdi = job function, called as fn(worker, workers) on every worker.
; Returns when all of them are done.
dispatch:
    push rbx
    mov [job_fn], rdi
    mov rbx, [n_workers]
    cmp rbx, 1
    je .alone
    lock inc qword [job_gen]
    cmp qword [sleepers], 0
    je .run
    mov esi, IPI_WAKE
    call lapic_send
.run:
    xor edi, edi
    mov rsi, rbx
    call [job_fn]
    mov rax, [job_gen]
    mov rdx, [done_flags]
    mov ecx, 1
.wait:
    cmp rcx, rbx
    jae .done
    cmp [rdx], rax
    je .next
    pause
    jmp .wait
.next:
    add rdx, 64
    inc rcx
    jmp .wait
.done:
    pop rbx
    ret
.alone:
    xor edi, edi
    mov esi, 1
    call [job_fn]
    pop rbx
    ret

; rdi = worker, rsi = workers, rdx = total. Returns rax = first, rdx = end
; of this worker's share [total * w / n, total * (w + 1) / n).
share:
    mov r8, rdx
    mov r9, rsi
    mov rax, r8
    imul rax, rdi
    xor edx, edx
    div r9
    mov r10, rax
    lea rax, [rdi + 1]
    imul rax, r8
    xor edx, edx
    div r9
    mov rdx, rax
    mov rax, r10
    ret

; rdi = TSC ticks. Prints them as milliseconds.
put_ms:
    mov rax, rdi
    imul rax, rax, 1000
    xor edx, edx
    div qword [tsc_hz]
    mov rdi, rax
    jmp put_dec

; rdi = count, rsi = TSC ticks. Prints count per second with one decimal.
put_rate:
    test rsi, rsi
    jz .zero
    mov rax, rdi
    imul rax, [tsc_hz]
    imul rax, rax, 10
    xor edx, edx
    div rsi
    xor edx, edx
    mov ecx, 10
    div rcx
    push rdx
    mov rdi, rax
    call put_dec
    mov al, '.'
    call putc
    pop rax
    add al, '0'
    jmp putc
.zero:
    mov rdi, 0
    jmp put_dec

smp_print:
    mov rsi, str_cpus
    call puts
    mov rdi, [cpus]
    call put_dec
    mov rsi, str_threads
    call puts
    mov rdi, [n_workers]
    call put_dec
    mov rsi, str_simd
    call puts
    mov rsi, [simd_name]
    call puts
    cmp byte [x2apic], 0
    je .done
    mov rsi, str_x2apic_on
    call puts
.done:
    call put_newline
    ret

str_opt_threads: db "threads=", 0
str_opt_x2apic:  db "x2apic", 0
str_x2apic_on:   db ", x2APIC", 0
str_cpus:        db "cpus: ", 0
str_threads:     db ", threads ", 0
str_simd:        db ", ", 0
