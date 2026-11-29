; Reads the .t0 header in module 0 (layout: brain/architecture/model-format.md)
; and allocates activations and the KV cache.

T0_VERSION      equ 1
T0_HEADER       equ 4096
DEFAULT_CTX     equ 2048

L_ATTN_NORM     equ 0
L_Q_NORM        equ 1
L_K_NORM        equ 2
L_FFN_NORM      equ 3
L_QKV_Q         equ 4
L_QKV_D         equ 5
L_O_Q           equ 6
L_O_D           equ 7
L_GU_Q          equ 8
L_GU_D          equ 9
L_DOWN_Q        equ 10
L_DOWN_D        equ 11

model_init:
    push rbx
    push r12
    mov rbx, [module_base]
    test rbx, rbx
    jnz .have_module
    mov rsi, str_no_model
    jmp panic
.have_module:
    mov rax, [rbx]
    cmp rax, [t0_magic]
    je .magic_ok
    mov rsi, str_bad_magic
    jmp panic
.magic_ok:
    cmp dword [rbx + 8], T0_VERSION
    je .version_ok
    mov rsi, str_bad_version
    jmp panic
.version_ok:
    mov rax, [rbx + 144]
    cmp rax, [module_size]
    je .size_ok
    mov rsi, str_bad_size
    jmp panic
.size_ok:
    mov rsi, rbx
    add rsi, 16
    mov rdi, n_layers
    mov ecx, 8
.dims:
    lodsd
    stosq
    loop .dims
    mov eax, [rbx + 52]
    mov [m_eps], eax
    mov eax, [rbx + 56]
    mov [merge_bits], rax

    lea rsi, [rbx + 64]
    mov rdi, p_tok_index
    mov ecx, 9
.offsets:
    lodsq
    add rax, rbx
    stosq
    loop .offsets
    mov rax, [rbx + 136]
    mov [layer_stride], rax
    lea rsi, [rbx + 152]
    mov rdi, sp_endoftext
    mov ecx, 5
.specials:
    lodsd
    stosq
    loop .specials
    lea rsi, [rbx + 176]
    mov rdi, layer_rel
    mov ecx, 12
    rep movsq

    mov rax, [n_heads]
    imul rax, [head_dim]
    mov [q_dim], rax
    mov rax, [n_kv_heads]
    imul rax, [head_dim]
    mov [kv_dim], rax
    mov rax, [n_heads]
    xor edx, edx
    div qword [n_kv_heads]
    mov [kv_group], rax
    mov rax, [kv_dim]
    shl rax, 1
    add rax, [q_dim]
    mov [qkv_rows], rax

    mov rax, [dim]
    or rax, [q_dim]
    or rax, [hidden]
    test rax, 127
    jnz .bad_dims
    test qword [head_dim], 15
    jz .dims_ok
.bad_dims:
    mov rsi, str_bad_dims
    jmp panic
.dims_ok:
    vcvtsi2ss xmm0, xmm0, qword [head_dim]
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [c_one]
    vdivss xmm1, xmm1, xmm0
    vmovss [attn_scale], xmm1

    mov rax, [max_ctx]
    cmp rax, DEFAULT_CTX
    jbe .ctx_default
    mov rax, DEFAULT_CTX
.ctx_default:
    mov [ctx], rax
    mov rsi, str_opt_ctx
    call cmdline_value
    test rax, rax
    jz .ctx_done
    mov rsi, rax
    call parse_u64
    test rax, rax
    jz .ctx_done
    cmp rax, [max_ctx]
    jbe .ctx_set
    mov rax, [max_ctx]
.ctx_set:
    mov [ctx], rax
.ctx_done:

    mov rdi, [dim]
    shl rdi, 2
    call alloc
    mov [x_buf], rax
    mov rdi, [dim]
    shl rdi, 2
    call alloc
    mov [xb_buf], rax
    mov rdi, [qkv_rows]
    shl rdi, 2
    call alloc
    mov [qkv_buf], rax
    mov rdi, [q_dim]
    shl rdi, 2
    call alloc
    mov [att_buf], rax
    mov rdi, [hidden]
    shl rdi, 3
    call alloc
    mov [gu_buf], rax
    mov rdi, [hidden]
    shl rdi, 2
    call alloc
    mov [h_buf], rax
    mov rdi, [vocab]
    shl rdi, 2
    call alloc
    mov [logits], rax

    mov rax, [dim]
    cmp rax, [q_dim]
    jae .c1
    mov rax, [q_dim]
.c1:
    cmp rax, [hidden]
    jae .c2
    mov rax, [hidden]
.c2:
    mov r12, rax
    mov rdi, rax
    call alloc
    mov [act_q], rax
    mov rdi, r12
    shr rdi, 3
    call alloc
    mov [act_d], rax
    mov rdi, [ctx]
    add rdi, 8 + 15
    and rdi, ~15
    shl rdi, 2
    mov [scores_stride], rdi
    imul rdi, [n_workers]
    call alloc
    mov [scores], rax

    mov rax, [ctx]
    imul rax, [kv_dim]
    shl rax, 2
    mov [kv_layer_bytes], rax
    imul rax, [n_layers]
    mov r12, rax
    mov rdi, rax
    call alloc
    mov [k_cache], rax
    mov rdi, r12
    call alloc
    mov [v_cache], rax
    mov qword [pos], 0
    pop r12
    pop rbx
    ret

; rdi = layer index, rsi = field. Returns rax = its address.
layer_field:
    mov rax, rdi
    imul rax, [layer_stride]
    add rax, [p_layers]
    add rax, [layer_rel + rsi * 8]
    ret

model_print:
    mov rsi, str_model
    call puts
    mov rdi, [n_layers]
    call put_dec
    mov rsi, str_layers
    call puts
    mov rdi, [dim]
    call put_dec
    mov rsi, str_vocab
    call puts
    mov rdi, [vocab]
    call put_dec
    mov rsi, str_ctx
    call puts
    mov rdi, [ctx]
    call put_dec
    mov rsi, str_mib
    call puts
    mov rdi, [module_size]
    shr rdi, 20
    call put_dec
    mov rsi, str_mib_end
    call puts
    call put_newline
    ret

t0_magic:        db "TOKEN0", 0, 0
str_no_model:    db "no model: pass a .t0 file as Multiboot module 0", 0
str_bad_magic:   db "module 0 is not a token0 model file", 0
str_bad_version: db "model file format version is not 1", 0
str_bad_size:    db "module size does not match the model header", 0
str_bad_dims:    db "model dimensions must be multiples of 128 (head size of 16)", 0
str_opt_ctx:     db "ctx=", 0
str_model:       db "model: ", 0
str_layers:      db " layers, dim ", 0
str_vocab:       db ", vocab ", 0
str_ctx:         db ", context ", 0
str_mib:         db ", ", 0
str_mib_end:     db " MiB", 0
