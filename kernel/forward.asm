; Tokens through the model: KV cache updated, then the logits for the next
; one unless nothing will read them. A block of up to prefill_max tokens goes
; through together, so each weight row is read once for all of them.

; rdi = token, rsi = nonzero for the logits. Uses and advances pos.
forward:
    mov [one_id], edi
    mov rdx, rsi
    mov esi, 1
    mov rdi, one_id

; rdi = u32 token ids, rsi = count (1 to prefill_max), rdx = nonzero for the
; logits after the last one. Uses and advances pos by the count.
forward_batch:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [batch_n], rsi
    mov [want_logits], rdx

    mov r12, rdi
    xor r14d, r14d
.embed:
    mov eax, [r12 + r14 * 4]
    mov rdi, [dim]
    imul rdi, rax
    mov rsi, [p_emb_q]
    add rsi, rdi
    shr rdi, 4
    mov rdx, [p_emb_d]
    add rdx, rdi
    mov rdi, [dim]
    imul rdi, r14
    shl rdi, 2
    add rdi, [x_buf]
    mov rcx, [dim]
    call dequant_row
    inc r14
    cmp r14, [batch_n]
    jb .embed

    xor ebx, ebx
.layer:
    mov rdi, rbx
    mov rsi, L_ATTN_NORM
    call layer_field
    mov r12, rax
    call .norm_rows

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
    call matmul_batch

    xor r14d, r14d
.qk:
    mov rax, [pos]
    add rax, r14
    imul rax, [head_dim]
    shl rax, 2
    add rax, [p_rope]
    mov r15, rax

    mov rdi, rbx
    mov rsi, L_Q_NORM
    call layer_field
    mov r13, rax
    mov r12, [qkv_rows]
    imul r12, r14
    shl r12, 2
    add r12, [qkv_buf]
    mov rbp, [n_heads]
    call .norm_rope_heads

    mov rdi, rbx
    mov rsi, L_K_NORM
    call layer_field
    mov r13, rax
    mov rbp, [n_kv_heads]
    call .norm_rope_heads

    mov rax, rbx
    imul rax, [kv_layer_bytes]
    mov r13, rax
    mov rax, [pos]
    add rax, r14
    imul rax, [head_dim]
    lea r13, [r13 + rax * 2]
    mov rsi, [qkv_rows]
    imul rsi, r14
    add rsi, [q_dim]
    shl rsi, 2
    add rsi, [qkv_buf]
    mov rdx, [kv_dim]
    lea rdx, [rsi + rdx * 4]
    mov r8, [head_dim]
    xor ebp, ebp
.store_kv:
    mov rax, [ctx]
    imul rax, r8
    imul rax, rbp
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
    inc rbp
    cmp rbp, [n_kv_heads]
    jb .store_kv
    inc r14
    cmp r14, [batch_n]
    jb .qk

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
    call matmul_batch
    call .add_rows

    mov rdi, rbx
    mov rsi, L_FFN_NORM
    call layer_field
    mov r12, rax
    call .norm_rows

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
    call matmul_batch

    xor r14d, r14d
.silu:
    mov rax, [hidden]
    imul rax, r14
    shl rax, 2
    mov rdi, [h_buf]
    add rdi, rax
    mov rsi, [gu_buf]
    lea rsi, [rsi + rax * 2]
    mov rcx, [hidden]
    lea rdx, [rsi + rcx * 4]
    call silu_mul
    inc r14
    cmp r14, [batch_n]
    jb .silu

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
    call matmul_batch
    call .add_rows

    inc rbx
    cmp rbx, [n_layers]
    jb .layer

    cmp qword [want_logits], 0
    je .no_logits
    mov rsi, [batch_n]
    dec rsi
    imul rsi, [dim]
    shl rsi, 2
    add rsi, [x_buf]
    mov rdi, [xb_buf]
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
    mov rax, [batch_n]
    add [pos], rax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; r12 = norm weights. xb = rmsnorm(x), row by row.
.norm_rows:
    xor r14d, r14d
.norm_row:
    mov rax, [dim]
    imul rax, r14
    shl rax, 2
    mov rdi, [xb_buf]
    add rdi, rax
    mov rsi, [x_buf]
    add rsi, rax
    mov rdx, r12
    mov rcx, [dim]
    call rmsnorm
    inc r14
    cmp r14, [batch_n]
    jb .norm_row
    ret

; x += xb, row by row.
.add_rows:
    xor r14d, r14d
.add_row:
    mov rax, [dim]
    imul rax, r14
    shl rax, 2
    mov rdi, [x_buf]
    add rdi, rax
    mov rsi, [xb_buf]
    add rsi, rax
    mov rcx, [dim]
    call vec_add
    inc r14
    cmp r14, [batch_n]
    jb .add_row
    ret

; r12 = first head, rbp = head count, r13 = norm weights, r15 = RoPE row.
; Leaves r12 past the last head.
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
; layer cur_layer, for every token of the batch. Token t attends to positions
; up to pos + t.
job_attend:
    push rbx
    push r12
    push r13
    push r14
    push r15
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
    xor r14d, r14d
.token:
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
    mov r15, [q_dim]
    imul r15, r14
    add r15, rax
    shl r15, 2
    mov rdi, r15
    add rdi, [att_buf]
    mov rsi, [qkv_rows]
    imul rsi, r14
    add rsi, rax
    shl rsi, 2
    add rsi, [qkv_buf]
    mov r8, [pos]
    lea r8, [r8 + r14 + 1]
    mov r9, r12
    call attend
    inc r14
    cmp r14, [batch_n]
    jb .token
    inc rbx
    jmp .head
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; rdi = u32 token ids, rsi = count, rdx = nonzero for the logits after the
; last one. Feeds them prefill_max at a time.
prefill:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
.block:
    test r12, r12
    jz .done
    mov rsi, r12
    cmp rsi, [prefill_max]
    jbe .sized
    mov rsi, [prefill_max]
.sized:
    xor edx, edx
    cmp rsi, r12
    cmove rdx, r13
    sub r12, rsi
    mov rdi, rbx
    lea rbx, [rbx + rsi * 4]
    call forward_batch
    jmp .block
.done:
    pop r13
    pop r12
    pop rbx
    ret
