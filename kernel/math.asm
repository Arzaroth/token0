; Vector kernels. Each one repeats src/token0/quant.py and reference.py exactly:
; separate multiply and add, fixed accumulation order.

; Horizontal sum of ymm%1 into the low float of xmm%1, using xmm%2.
%macro HSUM8 2
    vextractf128 xmm%2, ymm%1, 1
    vaddps xmm%1, xmm%1, xmm%2
    vmovhlps xmm%2, xmm%2, xmm%1
    vaddps xmm%1, xmm%1, xmm%2
    vmovshdup xmm%2, xmm%1
    vaddss xmm%1, xmm%1, xmm%2
%endmacro

; rdi = f32 vector, rsi = length (multiple of 32). Fills act_q and act_d.
quantize_act:
    mov rdx, [act_q]
    mov rcx, [act_d]
    mov r8d, 32

; rdi = f32 vector, rsi = length (multiple of 32), rdx = int8 out, rcx = f32
; scales out, r8 = bytes from one int8 block to the next (scales: r8 / 8).
quantize_strided:
    mov r9, rcx
    mov rcx, r8
    shr rcx, 3
    mov r10, r8
    mov r8, rdx
    vmovaps ymm15, [c_abs_mask]
    vmovdqa ymm14, [c_pack_order]
.block:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm2, [rdi + 64]
    vmovups ymm3, [rdi + 96]
    vandps ymm4, ymm0, ymm15
    vandps ymm5, ymm1, ymm15
    vandps ymm6, ymm2, ymm15
    vandps ymm7, ymm3, ymm15
    vmaxps ymm4, ymm4, ymm5
    vmaxps ymm6, ymm6, ymm7
    vmaxps ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm5, xmm4
    vmaxps xmm4, xmm4, xmm5
    vmovshdup xmm5, xmm4
    vmaxss xmm4, xmm4, xmm5
    vdivss xmm4, xmm4, [c_127]
    vmovss [r9], xmm4
    vxorps xmm5, xmm5, xmm5
    vcmpneqss xmm7, xmm4, xmm5
    vmovss xmm6, [c_one]
    vdivss xmm6, xmm6, xmm4
    vandps xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6
    vmulps ymm0, ymm0, ymm6
    vmulps ymm1, ymm1, ymm6
    vmulps ymm2, ymm2, ymm6
    vmulps ymm3, ymm3, ymm6
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd ymm0, ymm14, ymm0
    vmovdqu [r8], ymm0
    add rdi, 128
    add r8, r10
    add r9, rcx
    sub rsi, 32
    jnz .block
    ret

PREFETCH_AHEAD  equ 2048

%macro MATVEC_ROWS 2
%1:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 16
    cmp rcx, r8
    jae .done
    vmovdqa ymm15, [c_ones16]
    mov r13, r9
    shr r13, 4
    mov r14, rcx
    imul r14, r9
    add rsi, r14
    mov r14, rcx
    imul r14, r13
    add rdx, r14
    mov r15, rcx
.row:
    mov rbx, [act_q]
    mov rbp, [act_d]
    mov r12, r9
    shr r12, 7
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
.group:
    prefetcht0 [rsi + PREFETCH_AHEAD]
    prefetcht0 [rsi + PREFETCH_AHEAD + 64]
    vcvtph2ps xmm4, [rdx]
    vmulps xmm4, xmm4, [rbp]
    vmovups [rsp], xmm4
%assign j 0
%rep 4
    vmovdqu ymm5, [rsi + 32 * j]
    vmovdqu ymm6, [rbx + 32 * j]
    vpsignb ymm6, ymm6, ymm5
    vpabsb ymm5, ymm5
%if %2
    vpxor ymm8, ymm8, ymm8
    vpdpbusd ymm8, ymm5, ymm6
    vcvtdq2ps ymm5, ymm8
%else
    vpmaddubsw ymm5, ymm5, ymm6
    vpmaddwd ymm5, ymm5, ymm15
    vcvtdq2ps ymm5, ymm5
%endif
    vbroadcastss ymm7, [rsp + 4 * j]
    vmulps ymm5, ymm5, ymm7
    vaddps ymm %+ j, ymm %+ j, ymm5
%assign j j + 1
%endrep
    add rsi, 128
    add rdx, 8
    add rbx, 128
    add rbp, 16
    dec r12
    jnz .group
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    HSUM8 0, 1
    vmovss [rdi + r15 * 4], xmm0
    inc r15
    cmp r15, r8
    jb .row
.done:
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endmacro

; rdi = out f32, rsi = int8 values of row 0, rdx = f16 scales of row 0,
; rcx = first row, r8 = end row, r9 = columns. Reads act_q and act_d.
; Both versions produce the same int32 lane sums, so the same bits.
matvec_rows:
    jmp [matvec_impl]

MATVEC_ROWS matvec_rows_avx2, 0
MATVEC_ROWS matvec_rows_vnni, 1

; rdi = out, rsi = int8 values, rdx = f16 scales, rcx = rows, r8 = columns,
; r9 = input vector. out = W @ x, rows split across the workers.
matmul:
    mov [mm_out], rdi
    mov [mm_q], rsi
    mov [mm_d], rdx
    mov [mm_rows], rcx
    mov [mm_cols], r8
    mov rdi, r9
    mov rsi, r8
    call quantize_act
    mov rdi, job_matvec
    jmp dispatch

job_matvec:
    mov rdx, [mm_rows]
    call share
    mov rcx, rax
    mov r8, rdx
    mov rdi, [mm_out]
    mov rsi, [mm_q]
    mov rdx, [mm_d]
    mov r9, [mm_cols]
    jmp matvec_rows

; rdi = out, rsi = x, rdx = f32 weights, rcx = n (multiple of 8).
rmsnorm:
    vxorps ymm0, ymm0, ymm0
    xor eax, eax
.sum:
    vmovups ymm1, [rsi + rax * 4]
    vmulps ymm1, ymm1, ymm1
    vaddps ymm0, ymm0, ymm1
    add rax, 8
    cmp rax, rcx
    jb .sum
    HSUM8 0, 1
    vcvtsi2ss xmm1, xmm1, rcx
    vdivss xmm0, xmm0, xmm1
    vaddss xmm0, xmm0, [m_eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [c_one]
    vdivss xmm1, xmm1, xmm0
    vbroadcastss ymm1, xmm1
    xor eax, eax
.scale:
    vmulps ymm0, ymm1, [rsi + rax * 4]
    vmulps ymm0, ymm0, [rdx + rax * 4]
    vmovups [rdi + rax * 4], ymm0
    add rax, 8
    cmp rax, rcx
    jb .scale
    ret

; ymm0 = x, returns ymm0 = exp(x). Clobbers ymm1-ymm3.
vexp:
    vmaxps ymm0, ymm0, [c_exp_lo]
    vminps ymm0, ymm0, [c_exp_hi]
    vmulps ymm1, ymm0, [c_log2e]
    vroundps ymm1, ymm1, 0
    vmulps ymm2, ymm1, [c_ln2_hi]
    vsubps ymm0, ymm0, ymm2
    vmulps ymm2, ymm1, [c_ln2_lo]
    vsubps ymm0, ymm0, ymm2
    vmovaps ymm2, [c_exp_p0]
%assign k 1
%rep 5
    vmulps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [c_exp_p %+ k]
%assign k k + 1
%endrep
    vmulps ymm3, ymm0, ymm0
    vmulps ymm2, ymm2, ymm3
    vaddps ymm2, ymm2, ymm0
    vaddps ymm2, ymm2, [c_one8]
    vcvtps2dq ymm1, ymm1
    vpaddd ymm1, ymm1, [c_127i]
    vpslld ymm1, ymm1, 23
    vmulps ymm0, ymm2, ymm1
    ret

; rdi = out, rsi = gate, rdx = up, rcx = n. out = gate / (1 + exp(-gate)) * up.
silu_mul:
    xor r8d, r8d
.loop:
    vmovups ymm4, [rsi + r8 * 4]
    vxorps ymm0, ymm4, [c_sign_mask]
    call vexp
    vaddps ymm0, ymm0, [c_one8]
    vdivps ymm0, ymm4, ymm0
    vmulps ymm0, ymm0, [rdx + r8 * 4]
    vmovups [rdi + r8 * 4], ymm0
    add r8, 8
    cmp r8, rcx
    jb .loop
    ret

; rdi = head vector (in place), rsi = cos row, rcx = half the head size.
; The sines follow the cosines.
rope:
    lea rdx, [rsi + rcx * 4]
    lea r8, [rdi + rcx * 4]
    xor eax, eax
.loop:
    vmovups ymm0, [rdi + rax * 4]
    vmovups ymm1, [r8 + rax * 4]
    vmovups ymm2, [rsi + rax * 4]
    vmovups ymm3, [rdx + rax * 4]
    vmulps ymm4, ymm0, ymm2
    vmulps ymm5, ymm1, ymm3
    vsubps ymm4, ymm4, ymm5
    vmulps ymm5, ymm1, ymm2
    vmulps ymm6, ymm0, ymm3
    vaddps ymm5, ymm5, ymm6
    vmovups [rdi + rax * 4], ymm4
    vmovups [r8 + rax * 4], ymm5
    add rax, 8
    cmp rax, rcx
    jb .loop
    ret

; rdi = x (in place), rsi = y, rcx = n. x += y.
vec_add:
    xor eax, eax
.loop:
    vmovups ymm0, [rdi + rax * 4]
    vaddps ymm0, ymm0, [rsi + rax * 4]
    vmovups [rdi + rax * 4], ymm0
    add rax, 8
    cmp rax, rcx
    jb .loop
    ret

; rdi = out, rsi = int8 row, rdx = f16 scales of the row, rcx = n.
dequant_row:
    xor eax, eax
.block:
    vcvtph2ps xmm1, [rdx]
    vbroadcastss ymm1, xmm1
%assign j 0
%rep 4
    vpmovsxbd ymm0, [rsi + rax + 8 * j]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [rdi + rax * 4 + 32 * j], ymm0
%assign j j + 1
%endrep
    add rdx, 2
    add rax, 32
    cmp rax, rcx
    jb .block
    ret

; rdi = f32 vector, rsi = n. Returns rax = index of the first maximum.
argmax:
    vmovss xmm0, [rdi]
    xor eax, eax
    mov ecx, 1
.loop:
    cmp rcx, rsi
    jae .done
    vmovss xmm1, [rdi + rcx * 4]
    vcomiss xmm1, xmm0
    jbe .next
    vmovaps xmm0, xmm1
    mov rax, rcx
.next:
    inc rcx
    jmp .loop
.done:
    ret

; Attention for one query head.
; rdi = out, rsi = q, rdx = f16 keys at position 0, rcx = f16 values at position 0,
; r8 = positions (>= 1), r9 = scores row (positions + 8 floats).
; Uses head_dim and attn_scale.
attend:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rcx
    mov r14, r8
    mov r15, [head_dim]
    mov rbx, r9
    xor r9d, r9d
.score:
    vxorps ymm0, ymm0, ymm0
    xor eax, eax
.dot:
    vcvtph2ps ymm1, [rdx + rax * 2]
    vmulps ymm1, ymm1, [rsi + rax * 4]
    vaddps ymm0, ymm0, ymm1
    add rax, 8
    cmp rax, r15
    jb .dot
    HSUM8 0, 1
    vmulss xmm0, xmm0, [attn_scale]
    vmovss [rbx + r9 * 4], xmm0
    lea rdx, [rdx + r15 * 2]
    inc r9
    cmp r9, r14
    jb .score

    vmovss xmm4, [rbx]
    mov ecx, 1
.max:
    cmp rcx, r14
    jae .exp
    vmaxss xmm4, xmm4, [rbx + rcx * 4]
    inc rcx
    jmp .max
.exp:
    vbroadcastss ymm4, xmm4
    xor r9d, r9d
.exp_loop:
    vmovups ymm0, [rbx + r9 * 4]
    vsubps ymm0, ymm0, ymm4
    call vexp
    vmovups [rbx + r9 * 4], ymm0
    add r9, 8
    cmp r9, r14
    jb .exp_loop
    vxorps xmm0, xmm0, xmm0
    xor ecx, ecx
.sum:
    vaddss xmm0, xmm0, [rbx + rcx * 4]
    inc rcx
    cmp rcx, r14
    jb .sum
    vmovss xmm1, [c_one]
    vdivss xmm1, xmm1, xmm0

    xor eax, eax
    vxorps ymm0, ymm0, ymm0
.clear:
    vmovups [r12 + rax * 4], ymm0
    add rax, 8
    cmp rax, r15
    jb .clear
    xor r9d, r9d
.acc:
    vmulss xmm2, xmm1, [rbx + r9 * 4]
    vbroadcastss ymm2, xmm2
    xor eax, eax
.acc_dim:
    vcvtph2ps ymm3, [r13 + rax * 2]
    vmulps ymm3, ymm2, ymm3
    vaddps ymm3, ymm3, [r12 + rax * 4]
    vmovups [r12 + rax * 4], ymm3
    add rax, 8
    cmp rax, r15
    jb .acc_dim
    lea r13, [r13 + r15 * 2]
    inc r9
    cmp r9, r14
    jb .acc
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

align 32
c_abs_mask:     times 8 dd 0x7FFFFFFF
c_sign_mask:    times 8 dd 0x80000000
c_pack_order:   dd 0, 4, 1, 5, 2, 6, 3, 7
c_ones16:       times 16 dw 1
c_one8:         times 8 dd 1.0
c_127i:         times 8 dd 127
c_exp_lo:       times 8 dd -87.0
c_exp_hi:       times 8 dd 88.0
c_log2e:        times 8 dd 1.44269504088896341
c_ln2_hi:       times 8 dd 0.693359375
c_ln2_lo:       times 8 dd -2.12194440e-4
c_exp_p0:       times 8 dd 1.9875691500e-4
c_exp_p1:       times 8 dd 1.3981999507e-3
c_exp_p2:       times 8 dd 8.3334519073e-3
c_exp_p3:       times 8 dd 4.1665795894e-2
c_exp_p4:       times 8 dd 1.6666665459e-1
c_exp_p5:       times 8 dd 5.0000001201e-1
c_one:          dd 1.0
c_127:          dd 127.0
