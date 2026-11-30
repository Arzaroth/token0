# Performance

Decode streams every weight once per token (616 MiB for Qwen3-0.6B), so
memory bandwidth sets the ceiling; compute matters only while one or two
cores cannot saturate the bus.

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
- **AVX-512 VNNI** (`vpdpbusd`, on ymm registers) replaces `vpmaddubsw` and
  `vpmaddwd` when CPUID has AVX512F, AVX512VL and AVX512_VNNI: about +3% on
  one thread, nothing once memory-bound. Same int32 lane sums, so the same
  bits; `novnni` forces AVX2. Using EVEX encodings needs the AVX-512 state
  bits in XCR0, which `cpu_enable_simd` sets when CPUID 0xD offers them.

Not done, on purpose: 4-row blocking (the activation row already sits in L1,
and the bus, not the loads, is the limit) and batched prefill (Later in the
roadmap; it is where llama.cpp wins).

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
saturate memory (about 60 GB/s); prefill is token by token, so llama.cpp's
batched matrix-matrix prefill is several times faster. Eight vCPUs on eight
host cores are slower than four because they compete with the host. The
prefill column was measured after prompt tokens stopped computing logits
(2026-11-30), on a host too busy for an 8-thread figure.

## First prompt after boot

The first prompt after boot prefills slower (as low as 41 tok/s on one
thread): under KVM the first touch of each model page is slow, and the
kernel does not touch the model while booting, so it is ready in about
230 ms.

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

- `kernel/math.asm`, `kernel/main.asm` (`run_bench`, `simd_select`),
  `kernel/boot.asm` (`cpu_enable_simd`)
