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

## Both Multiboot headers, GRUB on Multiboot2 (2026-12-03)

GRUB under UEFI leaves no RSDP in low memory and Multiboot 1 has no field
for it, so the MADT was out of reach and the core count fell back to a
timing rule that loses late vCPUs on a busy host. Multiboot2 hands over a
copy of the RSDP, so GRUB now boots the kernel with `multiboot2`. QEMU's
`-kernel`, which the tests and `token0 run` use, only speaks Multiboot 1,
so the kernel keeps that header too and turns Multiboot2 information into
the Multiboot1 layout at the top of `kmain`: one reader per field, not two.

## 64 GiB identity map on 2 MiB pages (2026-11-29)

Every page is a 2 MiB page: weights are streamed sequentially and 4 KiB pages
would cost TLB misses for nothing. 64 GiB covers any machine that would run a
small model; the 3 to 4 GiB window is uncached because the local APIC and
other MMIO live there.

## A framebuffer console from GRUB, not a UEFI loader (2026-11-30)

UEFI machines have no VGA text mode, so the screen there is the GOP
framebuffer. GRUB already boots the ISO under UEFI and passes the
framebuffer through Multiboot, so the kernel only draws text into it: no
PE/COFF image, no boot services, the same Multiboot entry everywhere. The
ISO's `grub.cfg` asks for text under BIOS, so BIOS boots keep VGA text. The font is token0's
own, drawn as `0b` rows in `kernel/font.asm`: no third-party font, no
generator, nothing outside the NASM source tree. The
framebuffer is mapped write-combining through the PAT, since firmware MTRRs
usually leave it uncached and redrawing the screen on every scrolled line
would crawl.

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

## Broadcast INIT-SIPI, the MADT for the count (2026-12-01)

Cores are still started by broadcast INIT-SIPI, so disabled cores receive
the INIT too, but the MADT is read for how many to wait for: CPUID leaf 1
counts one package and is not trusted at 1, so the wait could only end on a
quiet spell, which cost 10 ms on one core and lost late cores on a loaded
host. Reading the MADT is a short scan and a table walk, no AML. Without a
MADT (UEFI through GRUB) the CPUID rule stays: wait for its count or for
10 ms without a new core, 100 ms at most.

Replaces "Broadcast INIT-SIPI, no ACPI" (2026-11-29), which waited on
CPUID's count alone.

## Sleeping workers (2026-11-29)

Spinning workers are the fastest barrier, but a chat waits for input most of
the time and spinning keeps every host core at 100% under KVM. Workers halt
after a few milliseconds idle and are woken by an IPI that the BSP sends only
when someone sleeps, so generation pays nothing for it.

## Prefill while the user types (2026-12-01)

Time to first token is what a chat user feels, and the kernel spends most of
its life waiting for keys. So the wait does the work: it warms the model's
pages, feeds the template's opening, and feeds every pretoken of the line
that typing more cannot change. Only the last pretoken and the closing
template are left for Enter. It needs no new arithmetic: each fed token is
the same `forward` at the same position, so the cache holds the same bits
as feeding the whole prompt at Enter, and a backspace is a roll back of
`pos`. Warming is reads only and stays off while anything is dispatched, so
`prompt=`, `tokens=` and `bench=` never see it.

## Memory bandwidth is the ceiling (2026-11-29)

Decode streams all 616 MiB of weights per token. On the development machine
(Ryzen 7 7800X3D, DDR5) one core decodes at about 62 tok/s and two to four
reach about 96 tok/s, about 59 GB/s, close to the memory's limit; eight
vCPUs are slower because they compete with the host's own threads. Speed
work beyond this point means reading fewer bytes per token, not more
compute.

## Batched prefill keeps the single-token order (2026-12-01)

A prompt runs through the model in blocks, each weight row dotted against
every token of the block, but each output element is still summed exactly as
`matvec_rows` sums it: same blocks, same four accumulators, same pairwise
combine, no FMA. So the numpy reference needs no batched path, and a prompt
fed in blocks gives the same bits as fed token by token. To fit a block's
accumulators in registers, the loop walks one accumulator index at a time
(`j = 0..3`) rather than one group of four blocks at a time. Block size by
measurement on one thread with 64 prompt tokens: VNNI 8 / 12 / 16 gave about
135 / 135 / 150 tok/s, and 4 or 6 were slower than 8. 16 is the most the
EVEX registers and a one-zmm scale vector allow. AVX2 stops at 8, its
16-register limit.

## Special tokens in user text stay text (2026-11-29)

Hugging Face splits added tokens out of the input, so a message containing
`<|im_end|>` closes the turn. token0 (kernel and host) encodes them as
bytes, so what a user types can never forge a turn boundary. Ordinary text
tokenises identically either way.

## Sources

- none
