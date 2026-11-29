---
name: brain
description: Use and maintain the brain/ knowledge base - the committed docs describing how token0 works (stack, architecture, features, decisions, glossary). Invoke when the user asks how/where something works ("how does the kernel reach long mode", "what is in a .t0 file", "how is the matmul split across cores"), when onboarding, or when asked to update, audit, or fix the brain after a change. Read brain/BRAIN.md first; navigate via the indexes, not a whole-tree grep.
---

# The brain

`brain/` is the committed knowledge base: how token0 works, written so you can
answer without reading the source. Use it as the first stop for understanding,
and keep it true to the code.

## Navigating (to answer a question)

1. Open `brain/BRAIN.md` - the entry index. It has a topic table and a **Find by
   question** table.
2. Drill via the sub-indexes: `brain/architecture/index.md` (the how: boot, console,
   model format, inference, tokenizer, SMP, tests) and
   `brain/features/index.md` (the what: host tools, command line, chat). Don't grep
   the whole tree; the indexes are the routing layer.
3. Land on the leaf doc. It is self-contained and ends with a `## Sources` list
   of the real code paths - follow those only if the doc isn't enough or you
   suspect drift.
4. Terms -> `brain/glossary.md`. Rationale / "why" -> `brain/decisions.md`.
   Toolchain and tasks -> `brain/stack.md`.

Structure:

```
brain/BRAIN.md                 root index + find-by-question + feature catalog
brain/stack.md  glossary.md  decisions.md
brain/architecture/index.md    one doc per layer
brain/features/index.md        one doc per user-facing feature
```

## Maintaining (after a change)

The brain is load-bearing and the rule is in `CLAUDE.md` ("The brain"). The code
is the source of truth - if a doc disagrees with reality, fix the doc.

- A change that makes a brain doc wrong fixes that doc in the **same branch**.
- New user-facing feature (a host subcommand, a command line option, a chat
  command) -> its `brain/features/*.md`, a row in `brain/features/index.md`
  and the catalog in `brain/BRAIN.md`. New kernel subsystem -> add or update a
  `brain/architecture/*.md` and its index row. A `(Planned)` doc that ships
  loses the marker and gets real `## Sources`.
- A change to the `.t0` layout updates `brain/architecture/model-format.md`
  in the same commit as the format version bump.
- New non-obvious decision -> append it to `brain/decisions.md` with its "why"
  and date. New term -> `brain/glossary.md`.
- Style: dense, skimmable, present tense, normal prose. No em-dashes.
  Cross-link siblings with relative markdown links. Cite source paths instead
  of restating code. End each doc with `## Sources`.

## Auditing (drift check on request)

When asked to verify the brain matches reality:

1. Scope it to the relevant leaf doc(s) - don't re-audit everything.
2. For each, read the `## Sources` paths and confirm the doc's claims still hold
   (labels, options, offsets, register conventions, file locations, behaviour).
3. Where they diverge, the code wins: correct the doc. Note what you changed.
4. If a whole subsystem moved or a feature shipped or was removed, update the
   indexes (`BRAIN.md`, the two `index.md`) too so navigation stays accurate.

For a broad audit, fan out read-only agents (one per architecture or feature
doc) that each diff their doc against its `## Sources`, then apply the fixes.
