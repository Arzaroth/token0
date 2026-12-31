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
- [x] Native Blood host tools and test suite built with mise. GitHub Actions
      runs QEMU under KVM and enforces 98% host line coverage with kcov.
      Keep the original Python and NumPy implementation for regenerating
      independent test vectors with `mise run golden`.

## M1 - Model file and reference

- [x] `token0 convert`: BF16 safetensors + `tokenizer.json` to a `.t0` file.
      Decided: Q8_0 as row-split int8 values followed by f16 block scales,
      scale rounded to f16 before quantising; tied embedding stored once and
      used as the LM head; tokenizer vocab decoded to raw bytes and merges as
      a prebuilt open-addressing hash table, so the kernel does no parsing.
- [x] `token0 tiny`: a random model with the same layout and small
      dimensions, so CI never downloads the checkpoint.
- [x] `token0 reference` runs the kernel's arithmetic in Blood (int8 activations
      per block, f32 accumulation). With `--trace`, compare each generated
      token and its logit bits with the kernel and the NumPy vectors.
      Also checked against an f32 forward of the
      original weights (cosine 0.9995 on Qwen3-0.6B). Decided: no FMA and
      fixed accumulation orders, so the comparison is exact.
- [x] The Blood and kernel tokenizers use Qwen2 pre-tokenisation approximated
      over ASCII classes and lowest-rank BPE. The ASCII corpus matches
      Hugging Face `tokenizers`. Keep RoPE as a precomputed table in the file.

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

## M7 - Chat

- [ ] Sampling: temperature, top-k, top-p with a seeded xorshift, `seed=`
      on the command line (RDRAND or the TSC otherwise), `/retry` to
      regenerate the last reply. The reference draws from the same generator
      in the same f32 softmax order, so a seeded run stays token-exact; top-p
      breaks ties the same way in both. Qwen3 warns that greedy decoding in
      thinking mode loops, so `/think` is the case this fixes.
- [ ] `/undo` drops the last turn through the existing cache rollback;
      `system=TEXT` and `/system` set a system message; arrow keys and line
      history on PS/2 (the `0xE0` prefix is skipped today) and on COM1 (ANSI
      escapes), without breaking the prefill while typing.
- [ ] A full context drops the oldest turns, keeping the system message, and
      re-prefills the rest in blocks instead of asking for `/clear`. Decided
      ahead: re-prefill rather than re-rotating cached keys, whose f16
      rounding the reference would have to mirror.
- [ ] Unicode-correct pre-tokenisation: `token0 convert` writes a compact
      code point class table (letter, number, other) into the `.t0` file
      (format version bump), the kernel decodes UTF-8 and looks it up;
      checked against Hugging Face on a multilingual corpus.

## M8 - Past the bandwidth ceiling

- [ ] Prompt-lookup speculative decoding: draft the next tokens from n-gram
      matches in the context, verify them in one batched pass, keep the
      longest prefix the model agrees with, roll back the rest. Batched
      passes give the same bits as token by token, so output is unchanged.
      Needs a batched LM head (prefill computes no logits today). With
      sampling, a draft is accepted only when the seeded draw picks it.
      Open: the acceptance rate on free chat, as opposed to code or quoting.
- [ ] The heap spans every available region, above the PCI hole and 4 GiB
      (from TODO.md), so larger models and contexts fit.
- [ ] 4-bit weights (Q4_0-like, about 4.5 bits a weight) as a second weight
      type, embedding and LM head possibly kept Q8_0: about 350 MiB read per
      token instead of 616, so roughly 1.7x decode at saturation. Format
      version bump, AVX2 and VNNI dot products, quality measured against f32
      as for Q8_0.
- [ ] Larger Qwen3 dense models (1.7B, 4B) through the same format; both
      have tied embeddings, as `token0 convert` requires.

## M9 - GPU

Decided: the first target is NVIDIA Ada, an RTX 4080 SUPER (AD103, 16 GB
GDDR6X, about 736 GB/s, so decode bandwidth goes up roughly tenfold, and
models far past 0.6B fit in VRAM). The integrated Radeon 610M shares system
RAM and gains nothing over the CPU. NVIDIA firmware (GSP-RM, booter, FWSEC)
is supplied by the user as Multiboot modules, like the model, and never sits
in this repository. The CPU path stays, and stays the fallback.

- [ ] PCI enumeration (ECAM from the ACPI MCFG), BAR mapping above 4 GiB,
      reading the GPU's identity.
- [ ] Bring-up through GSP: run the booter and FWSEC, start GSP-RM from the
      firmware module, then drive it over its RPC message queues to get
      memory, a channel and a compute context. Nouveau's r535 GSP code
      (MIT) is the map, with nvdriver (MIT, Rust; Linux and Windows
      drivers, GSP-RM booted under VFIO on an RTX 5090, Ada not yet run
      on hardware) as a second one; mirror their sequence, not their code.
- [ ] Weights and KV cache copied into VRAM, work submitted on a channel,
      completion polled (no interrupts, as everywhere else).
- [ ] Compute kernels for the forward pass, with the same accumulation order
      and no fused multiply-add, so GPU logits are bit-identical to the
      reference and to the CPU path.
- [ ] Tests: a VFIO passthrough rig for the boot tests on the GPU, opt-in
      like `TOKEN0_MODEL`; CI keeps testing the CPU path.

Open:

- How the GPU code is written. Ada's machine code (SASS) is undocumented and
  PTX needs NVIDIA's compiler at run time. Either a host-side SASS assembler
  in `host/` built from community encodings and checked with
  `nvdisasm`, which keeps the GPU code hand-written assembly, or cubins
  produced by `ptxas` and loaded as a module, which brings in compiler
  output and NVIDIA's toolchain.
- Passing the 4080 SUPER through to a VM takes it away from the host for as
  long as the VM runs, including any screen it drives.
- GSP-RM's interface changes between firmware versions: pin one version and
  refuse any other, as the kernel does with `.t0` versions.

## Not planned

- Networking, a filesystem, user space: the machine exists to run the model.
