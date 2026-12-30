# Glossary

- **BSP**: bootstrap processor, the core the loader starts. It runs the chat
  and hands work to the APs.
- **AP**: application processor, every other core. Woken by INIT-SIPI-SIPI,
  spins waiting for jobs.
- **Module**: a file a Multiboot loader puts in memory next to the kernel
  (QEMU `-initrd`, GRUB `module`). Module 0 is the model.
- **`.t0` file**: token0's model file: header, tokenizer tables, quantised
  weights, all at fixed offsets the kernel reads in place.
- **Q8_0**: weights in blocks of 32 int8 values sharing one f16 scale.
- **Block**: those 32 values. Activations are quantised to int8 in blocks of
  the same size before a matmul.
- **Reference**: the Blood forward pass in `build/token0 reference`. Both
  the CLI and kernel are tested against the NumPy oracle.
- **Tiny model**: a random `.t0` with small dimensions, for tests.
- **Turn**: one user message and the assistant's reply. Turns share one KV
  cache until `/clear`.
- **Prefill / decode**: feeding the prompt's tokens (in blocks of up to 16,
  see [inference](architecture/inference.md)), then generating one token at
  a time.
- **Typing ahead**: feeding the next turn's prompt into the cache while its
  line is still being typed, as far as it is final.
- **Warming**: reading every page of the model once while waiting for
  input, so the hypervisor maps it before inference needs it.
- **Gate**: `mise run gate`; must be green before a merge or release.

## Sources

- none
