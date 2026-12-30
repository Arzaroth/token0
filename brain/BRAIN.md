# The brain

How token0 works, written so it can be understood without reading the source.
Start here, drill through the two indexes, land on a leaf doc. The code is the
source of truth: when a doc disagrees with it, fix the doc.

| Topic | Where |
|---|---|
| Stack, toolchain, tasks | [stack.md](stack.md) |
| How the pieces fit | [architecture/index.md](architecture/index.md) |
| What the user can do | [features/index.md](features/index.md) |
| Why it is shaped this way | [decisions/README.md](decisions/README.md) |
| Vocabulary | [glossary.md](glossary.md) |

## Find by question

| Question | Doc |
|---|---|
| How do I build, test or run it? | [stack.md](stack.md) |
| How does the machine get from power-on to long mode? | [architecture/boot.md](architecture/boot.md) |
| What memory is mapped, and how? | [architecture/boot.md](architecture/boot.md) |
| Where do the weights and the KV cache live? | [architecture/memory.md](architecture/memory.md) |
| What is in a `.t0` file? | [architecture/model-format.md](architecture/model-format.md) |
| How is a Q8_0 dot product computed? | [architecture/inference.md](architecture/inference.md) |
| How are the other cores used? | [architecture/smp.md](architecture/smp.md) |
| How are tokens per second measured? | [architecture/smp.md](architecture/smp.md) |
| How fast is it, compared with llama.cpp? | [architecture/performance.md](architecture/performance.md) |
| How is text turned into tokens? | [architecture/tokenizer.md](architecture/tokenizer.md) |
| Where does output go, where does input come from? | [architecture/console.md](architecture/console.md) |
| How do tests boot the kernel? | [architecture/testing.md](architecture/testing.md) |
| Which command line options exist? | [features/cmdline.md](features/cmdline.md) |
| What can I type in the chat? | [features/chat.md](features/chat.md) |
| How do I boot it on a real machine? | [features/boot-media.md](features/boot-media.md) |
| Why a flat binary and not an ELF? | [decisions/README.md](decisions/README.md) |
| What is a "module", a "block", a "turn"? | [glossary.md](glossary.md) |

## Feature catalog

| Feature | Doc |
|---|---|
| Host tools: convert, tiny, encode, reference, run | [features/host-tools.md](features/host-tools.md) |
| Chat in the kernel | [features/chat.md](features/chat.md) |
| Bootable ISO | [features/boot-media.md](features/boot-media.md) |
| Kernel command line | [features/cmdline.md](features/cmdline.md) |
