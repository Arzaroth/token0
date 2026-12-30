# Roadmap

The agreed backlog, in delivery order, with the decisions taken on each item so
they are not lost. How things work lives in [brain/](brain/BRAIN.md); the
vocabulary is in [brain/glossary.md](brain/glossary.md) and the reasoning
behind the shape in [brain/decisions/README.md](brain/decisions/README.md). Deferred chores
that are not features go in [TODO.md](TODO.md).

The target: a kernel that boots in under 100 ms into a multi-turn Qwen3-0.6B
chat and decodes faster than llama.cpp on the same cores, written from scratch
in NASM.

## M0 - Foundation

- [x] NASM flat kernel loaded by Multiboot 1 through the a.out kludge,
      long mode on identity-mapped 2 MiB pages (64 GiB, 3-4 GiB uncached for
      MMIO), exception IDT that prints vector, error, RIP and CR2.
- [x] COM1 and VGA text console, `isa-debug-exit` for tests.
- [x] Python host tools package, mise + uv toolchain, gate (`mise run check`),
      CI on GitHub Actions with QEMU under KVM, 98% line coverage floor.

## M1 - Model file and reference

- [x] `token0 convert`: BF16 safetensors + `tokenizer.json` to a `.t0` file.
      Decided: Q8_0 as row-split int8 values followed by f16 block scales,
      scale rounded to f16 before quantising; tied embedding stored once and
      used as the LM head; tokenizer vocab decoded to raw bytes and merges as
      a prebuilt open-addressing hash table, so the kernel does no parsing.
- [x] `token0 tiny`: a random model with the same layout and small
      dimensions, so CI never downloads the checkpoint.
- [x] `token0 reference`: numpy forward pass over the `.t0` file, doing the
      kernel's arithmetic (int8 activations per block, f32 accumulation) for
      token-exact comparisons. Also checked against an f32 forward of the
      original weights (cosine 0.9995 on Qwen3-0.6B). Decided: no FMA and
      fixed accumulation orders, so the comparison is exact.
- [x] Tokenizer reference in Python implementing what the kernel will do
      (Qwen2 pre-tokenisation approximated over ASCII classes, lowest-rank
      BPE), checked against Hugging Face `tokenizers` on a corpus: identical
      on ASCII text. Decided: RoPE as a precomputed table in the file.

## M2 - Single-core inference

- [x] Multiboot memory map and module discovery, bump allocator for
      activations and the KV cache above the module.
- [x] Kernels: Q8_0 x int8 dot product (AVX2 `vpmaddubsw` with sign trick,
      F16C scales), RMSNorm, QK-norm, RoPE, softmax, SiLU, argmax. Decided:
      vectorised polynomial exp; sin/cos from the file's RoPE table.
- [x] Forward pass with a KV cache, head-major per layer (f32, f16 since
      M5). Default context 2048 (`ctx=`).
- [x] `tokens=` on the command line: feed ids, greedy-generate, print ids;
      boot test checks them against the reference on the tiny model, bit for
      bit including the logits, and on Qwen3-0.6B with `TOKEN0_MODEL`.

## M3 - Tokenizer and chat

- [x] BPE encoder and byte decoder in the kernel, Qwen3 chat template,
      `<|im_end|>` stop, multi-turn with a persistent KV cache.
- [x] Line input from COM1 and PS/2 (scancode set 1, polled), backspace.
- [x] Commands: `/clear`, `/think`, `/nothink`, `/halt`, help for anything
      else; `prompt=` for one scripted turn; `token0 run` on the host.
      Decided: the context use is printed after every reply instead of a
      `/stats` command.

## M4 - Every core

- [x] Wake APs with broadcast INIT-SIPI-SIPI through a real-mode trampoline,
      count them as they check in.
- [x] Job barrier: generation counter, one done flag per core on its own
      cache line, spin with `pause`. Matmuls split by output rows, attention
      by query heads. Bit-identical results for any core count. Idle workers
      halt and are woken by an IPI.
- [x] `threads=` option.

## M5 - Speed

- [x] TSC calibrated against the PIT; tokens per second for prefill and
      decode after every reply; boot time.
- [x] `bench=P,N`: one warm-up pass, then prefill and decode rates, then exit.
- [x] Fused QKV and gate/up matmuls, prefetching 2 KiB ahead. Decided: no
      4-row blocking, the bus is the limit, not the loads.
- [x] AVX-512 VNNI path picked at boot when the CPU has it (`novnni`).
- [x] f16 KV cache (F16C on store and in attention), split across cores by
      kv head: half the cache, decode 20 to 30% faster at 1900 positions.
- [x] Benchmark against llama.cpp on the same machine and core counts:
      decode +41% on one thread, level at saturation; prefill slower
      (token by token), see `brain/architecture/performance.md`.
- [x] Batched (matrix-matrix) prefill: blocks of 16 prompt tokens (8 on
      AVX2), same bits as token by token; prefill 1.5x faster on one
      thread, 3x on four.
- [x] Work while the user types: the model warmed, the template's opening
      and finished words fed ahead, so Enter feeds only the last word and
      the closing template (time to first token after boot 108 -> 29 ms).

## M6 - Boot media

- [x] Bootable hybrid BIOS + UEFI ISO with GRUB, model as a module
      (`mise run iso`), tested under SeaBIOS and OVMF.
- [x] Framebuffer text console under UEFI (GOP mode kept by GRUB, own
      8x16 font, scaled on large screens, write-combining).
- [ ] Tested on real hardware.

## Later

- Sampling: temperature, top-k, top-p with a seeded xorshift.
- Larger Qwen3 dense models (1.7B, 4B) through the same format.

## Not planned

- GPUs, networking, a filesystem, user space: the machine exists to run the
  model.
