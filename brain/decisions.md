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

## Exact arithmetic, checked against numpy (2026-11-29)

The kernel will use separate multiply and add rather than FMA, and fixed
accumulation orders (eight lanes, four block accumulators), so a numpy
reference can repeat it bit for bit and a test can compare tokens and logits
exactly instead of within a tolerance. The cost is one extra instruction per
block in a memory-bound loop. The reference itself is checked against a
float64 forward pass of the original weights (cosine 0.9995 on Qwen3-0.6B).

## RoPE from a table in the model file (2026-11-29)

token0 stores a precomputed f32 table (2 MiB for 4096 positions at head dim
128) so the kernel needs no trigonometry and matches the reference exactly.
`--ctx` bounds the context.

## Tiny model trained, not random, for the tokenizer (2026-11-29)

The tiny checkpoint's weights are random, but its tokenizer is trained with
real BPE on a built-in corpus and written as a Hugging Face `tokenizer.json`,
so CI tests tokenizer parity without the 11 MB Qwen3 tokenizer. Its embedding
is scaled down (std 0.05) so the layers, not the tied embedding, drive the
next token and greedy output varies.

## Sources

- none
