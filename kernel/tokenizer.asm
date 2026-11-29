; Byte-level BPE over the .t0 tables, as src/token0/bpe.py does it.

CL_SPACE        equ 1
CL_NEWLINE      equ 2
CL_LETTER       equ 3
CL_DIGIT        equ 4
CL_OTHER        equ 5
NO_MERGE        equ 0xFFFFFFFF
FIB_HASH        equ 0x9E3779B97F4A7C15

byte_class:
%assign c 0
%rep 256
%if c = 10 || c = 13
    db CL_NEWLINE
%elif c = 9 || c = 11 || c = 12 || c = 32
    db CL_SPACE
%elif c >= '0' && c <= '9'
    db CL_DIGIT
%elif (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 128
    db CL_LETTER
%else
    db CL_OTHER
%endif
%assign c c + 1
%endrep

; edi = left id, esi = right id. Returns eax = rank (NO_MERGE when absent),
; edx = merged id.
merge_lookup:
    push rbx
    mov rax, rdi
    shl rax, 32
    or rax, rsi
    mov rdx, FIB_HASH
    imul rax, rdx
    mov ecx, 64
    sub rcx, [merge_bits]
    shr rax, cl
    mov rcx, [merge_bits]
    mov r8d, 1
    shl r8, cl
    dec r8
    mov rbx, [p_merges]
    mov r9, r8
.probe:
    mov rcx, rax
    shl rcx, 4
    mov edx, [rbx + rcx]
    cmp edx, NO_MERGE
    je .miss
    cmp edx, edi
    jne .next
    cmp [rbx + rcx + 4], esi
    jne .next
    mov eax, [rbx + rcx + 8]
    mov edx, [rbx + rcx + 12]
    pop rbx
    ret
.next:
    inc rax
    and rax, r8
    dec r9
    jns .probe
.miss:
    mov eax, NO_MERGE
    pop rbx
    ret

; rsi = text, rdx = its length, rdi = output ids (u32).
; Returns rax = number of ids written.
encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    push rdi
    mov r12, rsi
    mov r13, rdx
    mov r14, rdi
    xor ebx, ebx
.piece:
    cmp rbx, r13
    jae .done
    mov rdi, rbx
    call pretoken_end
    mov rbp, rax
    mov r15, r14
.bytes:
    movzx eax, byte [r12 + rbx]
    mov rcx, [p_byte_to_tok]
    mov eax, [rcx + rax * 4]
    mov [r14], eax
    add r14, 4
    inc rbx
    cmp rbx, rbp
    jb .bytes
    mov rdi, r15
    mov rsi, r14
    call bpe_merge
    mov r14, rax
    jmp .piece
.done:
    mov rax, r14
    pop rdi
    sub rax, rdi
    shr rax, 2
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; rdi = first id, rsi = end of the ids. Merges in place, lowest rank first,
; leftmost on ties. Returns rax = new end.
bpe_merge:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
.round:
    lea rax, [r12 + 4]
    cmp rax, r13
    jae .done
    mov r14d, NO_MERGE
    xor r15d, r15d
    mov rbx, r12
.scan:
    lea rax, [rbx + 4]
    cmp rax, r13
    jae .scanned
    mov edi, [rbx]
    mov esi, [rbx + 4]
    call merge_lookup
    cmp eax, r14d
    jae .no_better
    mov r14d, eax
    mov ebp, edx
    mov r15, rbx
.no_better:
    add rbx, 4
    jmp .scan
.scanned:
    cmp r14d, NO_MERGE
    je .done
    mov [r15], ebp
    lea rsi, [r15 + 8]
    lea rdi, [r15 + 4]
.shift:
    cmp rsi, r13
    jae .shifted
    mov eax, [rsi]
    mov [rdi], eax
    add rsi, 4
    add rdi, 4
    jmp .shift
.shifted:
    sub r13, 4
    jmp .round
.done:
    mov rax, r13
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; rdi = position i in the text (r12 = text, r13 = length, from encode).
; Returns rax = end of the piece starting at i.
pretoken_end:
    movzx eax, byte [r12 + rdi]
    movzx r8d, byte [byte_class + rax]
    lea r9, [rdi + 1]
    cmp al, "'"
    jne .letters
    cmp r9, r13
    jae .letters
    movzx ecx, byte [r12 + r9]
    or ecx, 0x20
    cmp ecx, 's'
    je .two
    cmp ecx, 't'
    je .two
    cmp ecx, 'm'
    je .two
    cmp ecx, 'd'
    je .two
    lea r10, [rdi + 2]
    cmp r10, r13
    jae .letters
    movzx edx, byte [r12 + r10]
    or edx, 0x20
    cmp ecx, 'r'
    je .want_e
    cmp ecx, 'v'
    je .want_e
    cmp ecx, 'l'
    jne .letters
    cmp edx, 'l'
    je .three
    jmp .letters
.want_e:
    cmp edx, 'e'
    jne .letters
.three:
    lea rax, [rdi + 3]
    ret
.two:
    lea rax, [rdi + 2]
    ret
.letters:
    cmp r8d, CL_LETTER
    je .letter_run
    cmp r8d, CL_SPACE
    je .maybe_prefix
    cmp r8d, CL_OTHER
    jne .digit
.maybe_prefix:
    cmp r9, r13
    jae .digit
    movzx eax, byte [r12 + r9]
    cmp byte [byte_class + rax], CL_LETTER
    jne .digit
.letter_run:
    mov rax, r9
.letter_loop:
    cmp rax, r13
    jae .ret
    movzx ecx, byte [r12 + rax]
    cmp byte [byte_class + rcx], CL_LETTER
    jne .ret
    inc rax
    jmp .letter_loop
.digit:
    cmp r8d, CL_DIGIT
    jne .punct
    mov rax, r9
    ret
.punct:
    mov rax, rdi
    cmp byte [r12 + rdi], ' '
    jne .punct_class
    cmp r9, r13
    jae .punct_class
    movzx ecx, byte [r12 + r9]
    cmp byte [byte_class + rcx], CL_OTHER
    jne .punct_class
    mov rax, r9
.punct_class:
    movzx ecx, byte [r12 + rax]
    cmp byte [byte_class + rcx], CL_OTHER
    jne .space
.punct_loop:
    cmp rax, r13
    jae .ret
    movzx ecx, byte [r12 + rax]
    cmp byte [byte_class + rcx], CL_OTHER
    jne .newlines
    inc rax
    jmp .punct_loop
.newlines:
    cmp rax, r13
    jae .ret
    movzx ecx, byte [r12 + rax]
    cmp byte [byte_class + rcx], CL_NEWLINE
    jne .ret
    inc rax
    jmp .newlines
.space:
    mov rax, rdi
    mov r10, -1
.space_loop:
    cmp rax, r13
    jae .space_end
    movzx ecx, byte [r12 + rax]
    movzx ecx, byte [byte_class + rcx]
    cmp ecx, CL_NEWLINE
    je .space_newline
    cmp ecx, CL_SPACE
    jne .space_end
    inc rax
    jmp .space_loop
.space_newline:
    mov r10, rax
    inc rax
    jmp .space_loop
.space_end:
    cmp r10, -1
    je .no_newline
    lea rax, [r10 + 1]
    ret
.no_newline:
    cmp rax, r13
    je .ret
    lea rcx, [rdi + 1]
    cmp rax, rcx
    je .ret
    dec rax
.ret:
    ret

; edi = token id. Prints its bytes.
put_token:
    mov rax, [p_tok_index]
    mov esi, [rax + rdi * 8]
    mov ecx, [rax + rdi * 8 + 4]
    add rsi, [p_tok_bytes]
    jmp put_bytes
