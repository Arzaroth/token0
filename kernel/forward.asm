; One token through the model: KV cache updated, then the logits for the next
; one unless nothing will read them.

; rdi = token, rsi = nonzero for the logits. Uses and advances pos.
forward:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [want_logits], rsi

    mov rax, [dim]
    imul rdi, rax
    mov rsi, [p_emb_q]
    add rsi, rdi
    shr rdi, 4
    mov rdx, [p_emb_d]
    add rdx, rdi
    mov rdi, [x_buf]
    mov rcx, rax
    call dequant_row

    xor ebx, ebx
.layer:
    mov rdi, rbx
    mov rsi, L_ATTN_NORM
    call layer_field
    mov rdx, rax
    mov rdi, [xb_buf]
    mov rsi, [x_buf]
    mov rcx, [dim]
    call rmsnorm

    mov rdi, rbx
    mov rsi, L_QKV_Q
    call layer_field
    mov r12, rax
    mov rdi, rbx
    mov rsi, L_QKV_D
    call layer_field
    mov rdx, rax
    mov rsi, r12
    mov rdi, [qkv_buf]
    mov rcx, [qkv_rows]
    mov r8, [dim]
    mov r9, [xb_buf]
    call matmul

    mov rax, [pos]
    imul rax, [head_dim]
    shl rax, 2
    add rax, [p_rope]
    mov r15, rax

    mov rdi, rbx
    mov rsi, L_Q_NORM
    call layer_field
    mov r13, rax
    mov r12, [qkv_buf]
    mov rbp, [n_heads]
    call .norm_rope_heads

    mov rdi, rbx
    mov rsi, L_K_NORM
    call layer_field
    mov r13, rax
    mov r12, [q_dim]
    shl r12, 2
    add r12, [qkv_buf]
    mov rbp, [n_kv_heads]
    call .norm_rope_heads

    mov rax, rbx
    imul rax, [kv_layer_bytes]
    mov r13, rax
    mov rax, [pos]
    imul rax, [head_dim]
    lea r13, [r13 + rax * 2]
    mov rsi, [q_dim]
    shl rsi, 2
    add rsi, [qkv_buf]
    mov rdx, [kv_dim]
    lea rdx, [rsi + rdx * 4]
    mov r8, [head_dim]
    xor r14d, r14d
.store_kv:
    mov rax, [ctx]
    imul rax, r8
    imul rax, r14
    lea rax, [r13 + rax * 2]
    mov rdi, rax
    add rdi, [k_cache]
    add rax, [v_cache]
    xor ecx, ecx
.store_kv_dim:
    vmovups ymm0, [rsi + rcx * 4]
    vcvtps2ph [rdi + rcx * 2], ymm0, 0
    vmovups ymm0, [rdx + rcx * 4]
    vcvtps2ph [rax + rcx * 2], ymm0, 0
    add rcx, 8
    cmp rcx, r8
    jb .store_kv_dim
    lea rsi, [rsi + r8 * 4]
    lea rdx, [rdx + r8 * 4]
    inc r14
    cmp r14, [n_kv_heads]
    jb .store_kv

    mov [cur_layer], rbx
    mov rdi, job_attend
    call dispatch

    mov rdi, rbx
    mov rsi, L_O_Q
    call layer_field
    mov r12, rax
    mov rdi, rbx
    mov rsi, L_O_D
    call layer_field
    mov rdx, rax
    mov rsi, r12
    mov rdi, [xb_buf]
    mov rcx, [dim]
    mov r8, [q_dim]
    mov r9, [att_buf]
    call matmul
    mov rdi, [x_buf]
    mov rsi, [xb_buf]
    mov rcx, [dim]
    call vec_add

    mov rdi, rbx
    mov rsi, L_FFN_NORM
    call layer_field
    mov rdx, rax
    mov rdi, [xb_buf]
    mov rsi, [x_buf]
    mov rcx, [dim]
    call rmsnorm

    mov rdi, rbx
    mov rsi, L_GU_Q
    call layer_field
    mov r12, rax
    mov rdi, rbx
    mov rsi, L_GU_D
    call layer_field
    mov rdx, rax
    mov rsi, r12
    mov rdi, [gu_buf]
    mov rcx, [hidden]
    shl rcx, 1
    mov r8, [dim]
    mov r9, [xb_buf]
    call matmul

    mov rdi, [h_buf]
    mov rsi, [gu_buf]
    mov rcx, [hidden]
    lea rdx, [rsi + rcx * 4]
    call silu_mul

    mov rdi, rbx
    mov rsi, L_DOWN_Q
    call layer_field
    mov r12, rax
    mov rdi, rbx
    mov rsi, L_DOWN_D
    call layer_field
    mov rdx, rax
    mov rsi, r12
    mov rdi, [xb_buf]
    mov rcx, [dim]
    mov r8, [hidden]
    mov r9, [h_buf]
    call matmul
    mov rdi, [x_buf]
    mov rsi, [xb_buf]
    mov rcx, [dim]
    call vec_add

    inc rbx
    cmp rbx, [n_layers]
    jb .layer

    cmp qword [want_logits], 0
    je .no_logits
    mov rdi, [xb_buf]
    mov rsi, [x_buf]
    mov rdx, [p_final_norm]
    mov rcx, [dim]
    call rmsnorm
    mov rdi, [logits]
    mov rsi, [p_emb_q]
    mov rdx, [p_emb_d]
    mov rcx, [vocab]
    mov r8, [dim]
    mov r9, [xb_buf]
    call matmul

.no_logits:
    inc qword [pos]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; r12 = first head, rbp = head count, r13 = norm weights, r15 = RoPE row.
.norm_rope_heads:
    mov rdi, r12
    mov rsi, r12
    mov rdx, r13
    mov rcx, [head_dim]
    call rmsnorm
    mov rdi, r12
    mov rsi, r15
    mov rcx, [head_dim]
    shr rcx, 1
    call rope
    mov rax, [head_dim]
    lea r12, [r12 + rax * 4]
    dec rbp
    jnz .norm_rope_heads
    ret

; Attention for the query heads of this worker's share of the kv heads in
; layer cur_layer.
job_attend:
    push rbx
    push r12
    push r13
    mov r12, rdi
    mov rdx, [n_kv_heads]
    call share
    imul rax, [kv_group]
    imul rdx, [kv_group]
    mov rbx, rax
    mov r13, rdx
    mov rax, [scores_stride]
    imul rax, r12
    add rax, [scores]
    mov r12, rax
.head:
    cmp rbx, r13
    jae .done
    mov rax, rbx
    xor edx, edx
    div qword [kv_group]
    imul rax, [ctx]
    imul rax, [head_dim]
    add rax, rax
    mov rcx, [cur_layer]
    imul rcx, [kv_layer_bytes]
    add rax, rcx
    mov rdx, rax
    add rdx, [k_cache]
    mov rcx, rax
    add rcx, [v_cache]
    mov rax, rbx
    imul rax, [head_dim]
    shl rax, 2
    mov rsi, rax
    add rsi, [qkv_buf]
    mov rdi, rax
    add rdi, [att_buf]
    mov r8, [pos]
    inc r8
    mov r9, r12
    call attend
    inc rbx
    jmp .head
.done:
    pop r13
    pop r12
    pop rbx
    ret
