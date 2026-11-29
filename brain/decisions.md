# Decisions

Non-obvious choices and why they were made. Append, do not rewrite history;
when a decision is reversed, add the reversal with its reason.

## The name (2026-11-29)

token0: the first token, and ring 0, where everything here runs.

## Flat binary through the a.out kludge (2026-11-29)

Multiboot 1 with bit 16 set gives the loader the load and BSS addresses in
the header, so NASM emits one flat binary with `org 0x100000` and no linker
step. QEMU refuses 64-bit ELF kernels on `-kernel`; the kludge avoids the
ELF64 to ELF32 dance.

## 64 GiB identity map on 2 MiB pages (2026-11-29)

Every page is a 2 MiB page: weights are streamed sequentially and 4 KiB pages
would cost TLB misses for nothing. 64 GiB covers any machine that would run a
small model; the 3 to 4 GiB window is uncached because the local APIC and
other MMIO live there.

## Host tools in Python, kernel in assembly (2026-11-29)

Converting safetensors, building the merge hash table and computing a
reference forward pass are host-side jobs where numpy is the right tool. The
kernel itself stays pure NASM. The coverage floor applies to the host tools.

## Pre-tokenisation in the kernel (2026-11-29)

Encoding the whole message as one BPE sequence drifts from the real
tokenizer on punctuation and digits. token0 approximates Qwen2's
pre-tokenisation regex over byte classes so prompts tokenise as Hugging Face
does for ASCII text.

## Sources

- none
