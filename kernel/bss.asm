; Zero-initialised kernel state. Page tables first so they stay 4 KiB aligned.

pml4:       resb 4096
pdpt:       resb 4096
page_dirs:  resb MAPPED_GIB * 4096
idt:        resb 256 * 16
            alignb 64
stack:      resb STACK_SIZE
stack_top:
mb_magic:   resd 1
mb_info:    resd 1
mb1_info:   resb MB1_INFO_SIZE
mb1_module: resd 4
            alignb 16
mb_rsdp:    resb RSDP_V2_LEN
mb1_mmap:   resb MB1_MMAP_MAX * MB1_MMAP_ENTRY
cmdline:    resq 1
prompt_text: resq 1
cmdline_buf: resb CMDLINE_MAX
vga_pos:    resq 1
fb_base:    resq 1
fb_pitch:   resq 1
fb_size:    resq 1
fb_width:   resq 1
fb_height:  resq 1
fb_scale:   resq 1
fb_mask:    resq 1
fb_cols:    resq 1
fb_rows:    resq 1
fb_cells:   resq 1
fb_fg:      resd 1
fb_text:    resb FB_MAX_COLS * (FB_MAX_ROWS + 1)
num_buf:    resb 32
module_base:    resq 1
module_size:    resq 1
heap_ptr:       resq 1
heap_end:       resq 1

n_layers:       resq 1
dim:            resq 1
n_heads:        resq 1
n_kv_heads:     resq 1
head_dim:       resq 1
hidden:         resq 1
vocab:          resq 1
max_ctx:        resq 1
merge_bits:     resq 1
m_eps:          resd 1
attn_scale:     resd 1
p_tok_index:    resq 1
p_tok_bytes:    resq 1
p_byte_to_tok:  resq 1
p_merges:       resq 1
p_rope:         resq 1
p_emb_q:        resq 1
p_emb_d:        resq 1
p_final_norm:   resq 1
p_layers:       resq 1
layer_stride:   resq 1
sp_endoftext:   resq 1
sp_im_start:    resq 1
sp_im_end:      resq 1
sp_think:       resq 1
sp_end_think:   resq 1
layer_rel:      resq 12

q_dim:          resq 1
kv_dim:         resq 1
kv_group:       resq 1
qkv_rows:       resq 1
ctx:            resq 1
kv_layer_bytes: resq 1
pos:            resq 1
want_logits:    resq 1
batch_n:        resq 1
one_id:         resd 1
                alignb 8

x_buf:          resq 1
xb_buf:         resq 1
qkv_buf:        resq 1
att_buf:        resq 1
gu_buf:         resq 1
h_buf:          resq 1
logits:         resq 1
act_q:          resq 1
act_d:          resq 1
scores:         resq 1
k_cache:        resq 1
v_cache:        resq 1

line_buf:       resq 1
ids_buf:        resq 1
max_new:        resq 1
pf_base:        resq 1
pf_ahead:       resq 1
pf_ids:         resq 1
pf_queued:      resq 1
pf_marks:       resq 1
pf_n_marks:     resq 1
line_low:       resq 1
key_tsc:        resq 1
key_quiet:      resq 1
think_mode:     resb 1
last_cr:        resb 1
serial_present: resb 1
serial_tx_depth: resb 1
serial_tx_room: resb 1
ps2_shift:      resb 1
ps2_e0:         resb 1

lapic:          resq 1
ap_stacks:      resq 1
ap_next_id:     resd 1
                alignb 8
ap_online:      resq 1
cpus:           resq 1
n_workers:      resq 1
workers_set:    resq 1
sleepers:       resq 1
done_flags:     resq 1
job_fn:         resq 1
warm_end:       resq 1
warm_on:        resb 1
                alignb 64
job_gen:        resq 1
                alignb 64
warm_next:      resq 1
                alignb 64
mm_out:         resq 1
mm_q:           resq 1
mm_d:           resq 1
mm_rows:        resq 1
mm_cols:        resq 1
cur_layer:      resq 1
scores_stride:  resq 1

tsc_hz:         resq 1
pit_ticks:      resq 1
pit_last:       resw 1
t_boot:         resq 1
t_start:        resq 1
t_prefilled:    resq 1
t_decoded:      resq 1
x2apic:         resb 1
matvec_impl:    resq 1
matmat_impl:    resq 1
act_bias:       resq 1
prefill_max:    resq 1
simd_name:      resq 1
