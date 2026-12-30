# Performance

Decode streams every weight once per token (616 MiB for Qwen3-0.6B), plus
the KV cache of every past position, so memory bandwidth sets the ceiling;
compute matters only while one or two cores cannot saturate the bus.
Prefill streams the weights once per block of up to 16 prompt tokens, so it
is bound by compute instead.

## What the kernel does about it

- **Weights in place**, on 2 MiB pages, never copied
  ([memory](memory.md)).
- **Activations quantised once** per matmul by the BSP, shared read-only by
  every worker ([smp](smp.md)).
- **Fused matrices**: QKV and gate/up are one matmul each, so one dispatch
  and one activation quantisation instead of three and two.
- **No logits nobody reads**: the vocabulary projection streams the
  151936 x 1024 embedding matrix, 148 MiB of the 616 MiB a token costs.
  Prompt tokens before the last one and the end-of-turn tokens fed back for
  context skip it.
- **Prefetch** of the weight stream 2 KiB ahead of the matvec loop
  (`PREFETCH_AHEAD` in `kernel/math.asm`): about +9% on one thread; 4 KiB was
  as good, 512 bytes and 8 KiB worse.
- **f16 KV cache**: K and V are rounded to f16 on store (`vcvtps2ph`) and
  widened in `attend` (`vcvtph2ps`), 112 KiB per past position for
  Qwen3-0.6B instead of 224 KiB. Attention is split by kv head, so the
  query heads sharing one kv head read it on one core.
- **AVX-512 VNNI** (`vpdpbusd`, on ymm registers) replaces `vpmaddubsw` and
  `vpmaddwd` when CPUID has AVX512F, AVX512VL and AVX512_VNNI: about +3% on
  one thread, nothing once memory-bound. Same int32 lane sums, so the same
  bits; `novnni` forces AVX2. Using EVEX encodings needs the AVX-512 state
  bits in XCR0, which `cpu_enable_simd` sets when CPUID 0xD offers them.
- **Batched prefill**: a prompt goes through in blocks of 16 tokens (8 on
  AVX2), each weight block loaded once and dotted against every token of the
  block, with the bits of the single-token path
  ([inference](inference.md), [decisions](../decisions/README.md)). The VNNI loop
  biases the activations to unsigned once per matmul rather than fixing
  signs per token, and computes a block's 16 scales with one `vmulps`.

Not done, on purpose: 4-row blocking for decode (the activation row already
sits in L1, and the bus, not the loads, is the limit).

## Measuring

`bench=P,N` (see [cmdline](../features/cmdline.md)) runs one untimed pass
(under KVM the first touch of each guest page is slow), then feeds P tokens
and greedy-decodes N, and prints both rates. Compare with
`llama-bench -p P -n N -t T`.

On the development machine (Ryzen 7 7800X3D, DDR5, Linux host, token0 in a
KVM guest with `-smp 8`, Qwen3-0.6B Q8_0, 2026-11-29):

| Threads | token0 decode | llama.cpp tg128 | token0 prefill | llama.cpp pp64 |
|---|---|---|---|---|
| 1 | 70.9 tok/s | 50.4 tok/s | 92.2 tok/s | 155.6 tok/s |
| 2 | 97.1 | 77.5 | 129.9 | 306.6 |
| 4 | 100.7 | 95.2 | 143.9 | 597.0 |
| 8 | 88.6 | 87.1 | n/a | 1063.7 |

Decode is 41% faster than llama.cpp on one thread and level once both
saturate memory (about 60 GB/s). Eight vCPUs on eight host cores are slower
than four because they compete with the host. The prefill column predates
batched prefill (below): it was measured token by token after prompt tokens
stopped computing logits (2026-11-30), on a host too busy for an 8-thread
figure.

## Batched prefill

Prefill rate before and after it, on top of the f16 KV cache, best of
three, the two kernels interleaved run by run (2026-12-01, host load 2.4 to
6.5 from other benchmarks):

| Threads | 25 tokens, before | after | 1900 tokens, before | after |
|---|---|---|---|---|
| 1 | 92.4 tok/s | 136.4 tok/s | 57.9 tok/s | 79.1 tok/s |
| 4 | 142.3 | 433.0 | 102.1 | 296.4 |

Token by token, prefill was memory-bound like decode and gained little from
more cores; in blocks it is compute-bound and scales with them: about 1.5x
on one thread and 3x on four. Decode does not change. At 1900 tokens one
thread gains less (1.4x) because attention is still done token by token,
each token reading the whole cache, and its share grows with the context.
llama.cpp pp64 on the same machine: 155.6 (1 thread), 597.0 (4 threads).

## Long context

At 1900 positions the cache read per token (about 210 MiB in f16, 420 MiB
in f32) is no longer small next to the weights. Same machine, host busy with other
benchmarks (load 4 to 13), interleaved runs, best of three (2026-12-01):

| bench | Threads | f32 cache decode | f16 cache decode | f32 cache prefill | f16 cache prefill |
|---|---|---|---|---|---|
| 25,64 | 1 | 71.0 tok/s | 71.1 tok/s | 99.0 tok/s | 95.4 tok/s |
| 25,64 | 4 | 101.8 | 103.8 | 149.0 | 146.6 |
| 1900,64 | 1 | 33.3 | 39.9 | 53.9 | 63.5 |
| 1900,64 | 4 | 49.3 | 64.9 | 69.9 | 102.1 |

Short prompts do not change; at 1900 positions decode is 20 to 30% faster.
A second pass of the same runs agreed within the noise. Splitting attention
by kv head instead of query head measured no different from the f16 change
alone.

## First prompt after boot

Under KVM the first touch of each guest page is slow, and the kernel does
not touch the model while booting, so it is ready in about 10 ms of kernel
time. How slow depends on the host: when guest RAM sits on transparent
huge pages the model is about 300 faults and costs little; when the host
falls back to 4 KiB pages (fragmented memory) it is 157k faults and the
first prompt prefills as low as 25-41 tok/s. `bench=` hides this with its
untimed pass; `prompt=` and `tokens=` still pay it.

## Boot time

`ready: ... ms in the kernel`, Qwen3-0.6B under KVM with `tokens=1 n=1`,
20 boots per row, the two kernels back to back, Ryzen 7 7800X3D shared with
five other QEMU benchmarks (load 6-8), 2026-12-01:

| Cores | 0.7.0 min / median / max | now min / median / max |
|---|---|---|
| 1 | 36 / 44 / 57 ms | 9 / 10 / 17 ms |
| 4 | 33 / 35 / 63 ms | 9 / 12 / 15 ms |
| 8 | 32 / 34 / 46 ms | 8 / 9 / 14 ms |

0.7.0 spent 10 ms calibrating the TSC, 10 ms between INIT and STARTUP and
at least 10 ms more waiting for a quiet spell when CPUID's count was not
trusted; on the busy host it also came up short of cores in about one boot in
twenty (one of these 8-core boots came up with 7). Earlier runs saw 0.7.0
reach 99 ms and the new kernel 91 ms when the host descheduled the BSP's
vCPU. Now the SMP start-up takes 2 ms (the calibration window), and the
cores check in after 0.1-1 ms when the host is not starving their vCPU
threads.

What is left is mostly the console: every character costs about seven
exits to QEMU (LSR poll, THR write, the VGA cell and four CRTC writes for
the cursor), roughly 50-150 us a character on a busy host, so the five boot
lines cost 6-10 ms. Skipping the cursor update alone saved about a third of
it in a test build.

## While the user types

The chat does its work while waiting for keys (`read_line`'s idle function,
[chat](../features/chat.md)):

1. **Warming**: the workers and the BSP read one byte of every 4 KiB page
   of the model, 64 KiB per claim ([smp](smp.md)). It took 230 ms on 4
   cores and 340 ms on one on a busy host, so it is done before a line is
   typed.
2. **Opening tokens**: `<|im_start|>user\n` (3 tokens on Qwen3) is fed.
3. **Finished words**: each pretoken that is not the last of the line is
   fed as soon as the next byte is typed.

The idle function feeds known ids through `forward_batch`, up to one
prefill block per call, and Enter prefills the rest in blocks.

Time from Enter to the first reply byte, host-side, Qwen3-0.6B, `-smp 4`,
`Write a haiku about the sea.` (22 prompt tokens) typed at 8 characters a
second after 1.5 s, best of three, each layer on top of master with batched
prefill and the f16 KV cache (2026-12-01, load average about 2 while
sibling sessions ran). "4 KiB" backs guest RAM with a file on `/dev/shm`
to force the slow first touch; "huge pages" is QEMU's default.

| Kernel | 4 KiB first turn | 4 KiB second turn | huge pages first turn | huge pages second turn | fed ahead |
|---|---|---|---|---|---|
| master, no typing ahead | 108 ms | 53 ms | 54 ms | 50 ms | 0 |
| + warming | 54 ms | 53 ms | 56 ms | 50 ms | 0 |
| + opening tokens | 49 ms | 51 ms | 47 ms | 47 ms | 3 of 22 |
| + finished words | 29 ms | 29 ms | 27 ms | 28 ms | 10 of 22 |

Pasting the line at once 0.3 s after the prompt (4 KiB) leaves no word
finished before Enter: 111, 54, 53 and 55 ms for the first turn. Warming
removes the first-touch cost; the rest of the gain is the tokens no longer
fed after Enter. Boot to `ready` stays at 7 ms in the kernel on every
layer. What is left at Enter for the haiku line is the last pretoken (`.`)
and the closing template, 12 tokens in one prefill block.

Before batched prefill (token by token, 0.7.0 base, same setup on 4 KiB
pages) the same layers measured 189, 143, 120 and 72 ms.

## Qwen3-1.7B

1.8 GB per token (`-m 4G`), same 25-token prompt, best of three
(2026-11-30):

| Threads | decode | prefill |
|---|---|---|
| 1 | 26.7 tok/s | 31.6 tok/s |
| 2 | 33.0 | 38.5 |
| 4 | 33.2 | 40.1 |
| 8 | 30.2 | 35.2 |

Memory-bound from two threads (about 58 GB/s).

## Sources

- [kernel/math.asm](../../kernel/math.asm) (`attend`, the matmul loops), [kernel/forward.asm](../../kernel/forward.asm) (KV
  store, `job_attend`, `prefill`), [kernel/main.asm](../../kernel/main.asm) (`run_bench`,
  `simd_select`), [kernel/boot.asm](../../kernel/boot.asm) (`cpu_enable_simd`), [kernel/smp.asm](../../kernel/smp.asm)
  (`warm_step`), [kernel/chat.asm](../../kernel/chat.asm) (`chat_idle`)
