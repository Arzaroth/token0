; Text console on a 32-bit RGB linear framebuffer (what GRUB leaves under UEFI).
; The characters live in fb_text; scrolling redraws from it, never reads video memory.

FB_MAX_COLS     equ 320
FB_MAX_ROWS     equ 160
FB_MAX_SCALE    equ 8
FB_GREY         equ 0xAA

MBI_FLAG_FB     equ 1 << 12
MBI_FB_ADDR     equ 88
MBI_FB_PITCH    equ 96
MBI_FB_WIDTH    equ 100
MBI_FB_HEIGHT   equ 104
MBI_FB_BPP      equ 108
MBI_FB_TYPE     equ 109
MBI_FB_RED      equ 112
MBI_FB_TYPE_RGB equ 1

PDE_CACHE_BITS  equ 0x18
PDE_PAT_WC      equ 0x08

; Picks the screen and clears it: the framebuffer when the loader set a 32-bit
; RGB mode inside the identity map, the VGA text buffer otherwise.
console_init:
    cmp dword [mb_magic], MB_BOOT_MAGIC
    jne vga_clear
    mov esi, [mb_info]
    test dword [rsi], MBI_FLAG_FB
    jz vga_clear
    cmp byte [rsi + MBI_FB_TYPE], MBI_FB_TYPE_RGB
    jne vga_clear
    cmp byte [rsi + MBI_FB_BPP], 32
    jne vga_clear
    mov rdi, [rsi + MBI_FB_ADDR]
    mov eax, [rsi + MBI_FB_PITCH]
    mov ecx, [rsi + MBI_FB_HEIGHT]
    mov edx, [rsi + MBI_FB_WIDTH]
    test rdi, rdi
    jz vga_clear
    cmp ecx, 16
    jb vga_clear
    cmp edx, 8
    jb vga_clear
    lea r8, [rdx * 4]
    cmp rax, r8
    jb vga_clear
    mov [fb_pitch], rax
    mov [fb_height], rcx
    mov [fb_width], rdx
    imul rax, rcx
    mov [fb_size], rax
    add rax, rdi
    mov r8, MAPPED_GIB << 30
    cmp rax, r8
    ja vga_clear
    mov [fb_base], rdi

    mov eax, edx
    xor edx, edx
    mov r8d, 1280
    div r8d
    mov r9d, eax
    mov eax, ecx
    xor edx, edx
    mov r8d, 720
    div r8d
    cmp eax, r9d
    cmova eax, r9d
    cmp eax, 1
    adc eax, 0
    mov r9d, FB_MAX_SCALE
    cmp eax, r9d
    cmova eax, r9d
    mov [fb_scale], rax
    lea r8d, [rax - 1]
    imul r8d, eax
    shl r8d, 4
    add r8, fb_masks
    mov [fb_mask], r8
    mov r8d, eax
    shl r8d, 3
    mov eax, [fb_width]
    xor edx, edx
    div r8d
    mov r9d, FB_MAX_COLS
    cmp eax, r9d
    cmova eax, r9d
    mov [fb_cols], rax
    shl r8d, 1
    mov eax, [fb_height]
    xor edx, edx
    div r8d
    mov r9d, FB_MAX_ROWS
    cmp eax, r9d
    cmova eax, r9d
    mov [fb_rows], rax
    imul rax, [fb_cols]
    mov [fb_cells], rax

    xor r8d, r8d
    lea r9, [rsi + MBI_FB_RED]
    mov r10d, 3
.channel:
    mov eax, FB_GREY
    mov cl, 8
    sub cl, [r9 + 1]
    jbe .wide
    shr eax, cl
.wide:
    mov cl, [r9]
    shl eax, cl
    or r8d, eax
    add r9, 2
    dec r10d
    jnz .channel
    mov [fb_fg], r8d

    call fb_write_combining
    mov rdi, fb_text
    mov al, ' '
    mov rcx, [fb_cells]
    rep stosb
    mov rdi, [fb_base]
    mov rcx, [fb_size]
    shr rcx, 2
    xor eax, eax
    rep stosd
    mov qword [vga_pos], 0
    jmp fb_draw_cursor

; Maps the framebuffer's 2 MiB pages write-combining (PAT entry 1).
fb_write_combining:
    mov rax, [fb_base]
    mov rcx, rax
    add rcx, [fb_size]
    dec rcx
    shr rax, 21
    shr rcx, 21
.page:
    mov rdx, [page_dirs + rax * 8]
    and rdx, ~PDE_CACHE_BITS
    or rdx, PDE_PAT_WC
    mov [page_dirs + rax * 8], rdx
    inc rax
    cmp rax, rcx
    jbe .page
    wbinvd
    mov rax, cr3
    mov cr3, rax
    ret

; "screen: WxH framebuffer" in graphics mode, nothing in text mode.
fb_print:
    cmp qword [fb_base], 0
    je .done
    push rsi
    push rdi
    push rax
    mov rsi, str_screen
    call puts
    mov rdi, [fb_width]
    call put_dec
    mov al, 'x'
    call putc
    mov rdi, [fb_height]
    call put_dec
    mov rsi, str_screen_end
    call puts
    pop rax
    pop rdi
    pop rsi
.done:
    ret

; rcx = cell index. Returns rdi = address of the cell's top-left pixel.
fb_cell_addr:
    push rax
    push rdx
    mov rax, rcx
    xor edx, edx
    div qword [fb_cols]
    imul rax, [fb_scale]
    shl rax, 4
    imul rax, [fb_pitch]
    imul rdx, [fb_scale]
    shl rdx, 5
    add rax, rdx
    add rax, [fb_base]
    mov rdi, rax
    pop rdx
    pop rax
    ret

; rcx = cell index. Draws fb_text[rcx].
fb_draw_cell:
    push rdx
    mov edx, 1
    call fb_draw_cells
    pop rdx
    ret

; rcx = first cell, rdx = cell count, all on one text row. Draws them scanline by
; scanline, each font pixel a scale x scale square, eight pixels to a ymm store.
fb_draw_cells:
    push rax
    push rbx
    push rdi
    push rsi
    push r8
    push r9
    push r10
    push r11
    sub rsp, 96
    vmovdqu [rsp], ymm0
    vmovdqu [rsp + 32], ymm1
    vmovdqu [rsp + 64], ymm2
    call fb_cell_addr
    lea r9, [fb_text + rcx]
    vpbroadcastd ymm2, [fb_fg]
    xor esi, esi
.row:
    mov r11, [fb_scale]
.line:
    push rdi
    xor ebx, ebx
.cell:
    movzx eax, byte [r9 + rbx]
    shl eax, 4
    vpbroadcastb ymm0, [font - FONT_FIRST * 16 + rax + rsi]
    mov r8, [fb_mask]
    mov r10, [fb_scale]
.chunk:
    vpand ymm1, ymm0, [r8]
    vpcmpeqd ymm1, ymm1, [r8]
    vpand ymm1, ymm1, ymm2
    vmovdqu [rdi], ymm1
    add r8, 32
    add rdi, 32
    dec r10
    jnz .chunk
    inc rbx
    cmp rbx, rdx
    jb .cell
    pop rdi
    add rdi, [fb_pitch]
    dec r11
    jnz .line
    inc esi
    cmp esi, 16
    jb .row
    vmovdqu ymm0, [rsp]
    vmovdqu ymm1, [rsp + 32]
    vmovdqu ymm2, [rsp + 64]
    add rsp, 96
    pop r11
    pop r10
    pop r9
    pop r8
    pop rsi
    pop rdi
    pop rbx
    pop rax
    ret

; Redraws the cell at vga_pos with an underline in its last two font rows.
fb_draw_cursor:
    push rax
    push rcx
    push rdx
    push rdi
    push r8
    mov rcx, [vga_pos]
    call fb_draw_cell
    call fb_cell_addr
    mov rax, [fb_scale]
    imul rax, 14
    imul rax, [fb_pitch]
    add rdi, rax
    mov r8, [fb_scale]
    add r8, r8
    mov eax, [fb_fg]
.line:
    push rdi
    mov rcx, [fb_scale]
    shl rcx, 3
    rep stosd
    pop rdi
    add rdi, [fb_pitch]
    dec r8
    jnz .line
    pop r8
    pop rdi
    pop rdx
    pop rcx
    pop rax
    ret

; al = byte. Same rules as vga_putc; other control bytes become spaces.
fb_putc:
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    push r8
    push r9
    push r10
    push r11
    mov rcx, [vga_pos]
    call fb_draw_cell
    cmp al, 10
    je .newline
    cmp al, 13
    je .done
    cmp al, 8
    je .backspace
    cmp al, 0x80
    jb .ascii
    cmp al, 0xC0
    jb .done
    mov al, '?'
.ascii:
    cmp al, FONT_FIRST
    jb .blank
    cmp al, FONT_LAST
    jbe .print
.blank:
    mov al, ' '
.print:
    mov [fb_text + rcx], al
    call fb_draw_cell
    inc rcx
    mov [vga_pos], rcx
    jmp .scroll
.backspace:
    test rcx, rcx
    jz .done
    dec rcx
    mov byte [fb_text + rcx], ' '
    mov [vga_pos], rcx
    jmp .done
.newline:
    mov rax, rcx
    xor edx, edx
    div qword [fb_cols]
    inc rax
    imul rax, [fb_cols]
    mov [vga_pos], rax
.scroll:
    mov rcx, [fb_cells]
    cmp [vga_pos], rcx
    jb .done
    mov rax, [fb_cols]
    sub [vga_pos], rax
    lea rdi, [fb_text + rcx]
    mov rcx, rax
    mov al, ' '
    rep stosb
    xor ecx, ecx
.row:
    mov r8, [fb_cols]
    lea r9, [rcx + r8]
    mov r10, r9
    mov r11, rcx
    mov rsi, rcx
.col:
    mov al, [fb_text + rsi + r8]
    cmp al, [fb_text + rsi]
    je .same
    mov [fb_text + rsi], al
    cmp r10, rsi
    cmova r10, rsi
    lea r11, [rsi + 1]
.same:
    inc rsi
    cmp rsi, r9
    jb .col
    sub r11, r10
    jbe .next
    mov rcx, r10
    mov rdx, r11
    call fb_draw_cells
.next:
    mov rcx, r9
    cmp rcx, [fb_cells]
    jb .row
.done:
    call fb_draw_cursor
    pop r11
    pop r10
    pop r9
    pop r8
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
    ret

str_screen:     db "screen: ", 0
str_screen_end: db " framebuffer", 10, 0

; Per scale s, 8s dwords: the font bit that lights each pixel of a glyph row.
align 32
fb_masks:
%assign s 1
%rep FB_MAX_SCALE
%assign p 0
%rep 8 * s
    dd 0x80 >> (p / s)
%assign p p + 1
%endrep
%assign s s + 1
%endrep
