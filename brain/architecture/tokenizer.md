# Tokenizer

Byte-level BPE over the tables in the `.t0` file, implemented twice with the
same rules: in the kernel (`kernel/tokenizer.asm`) and on the host
(`host/bpe.blood` and the NumPy oracle). `host/chat_tests.blood` checks the kernel's prompt ids
against saved oracle values. `host/cli_tests.blood` checks Blood against the oracle and
`host/model_tests.blood` checks Blood against Hugging Face vectors.

## Pre-tokenisation

Qwen2's split regex, with Unicode classes approximated per byte: letters are
`A-Z`, `a-z` and every byte from 0x80 up; digits `0-9`; spaces are space, tab,
VT, FF; newlines CR, LF; everything else is "other". At each position the
first rule that matches wins:

1. a contraction: `'` then `s t m d` or `re ve ll`, any case;
2. an optional space or other byte, then a run of letters;
3. one digit;
4. an optional space, a run of other bytes, then any newlines;
5. whitespace up to and including its last newline;
6. a whitespace run, minus its last byte when more text follows (a single
   space before a word stays with the word);
7. whitespace.

Two deliberate differences from Hugging Face, on both sides: the NFC
normaliser is not applied, and special tokens typed in a message
(`<|im_end|>`, `<think>`) are encoded as plain text, so a user cannot
inject turn boundaries.

On ASCII text the split matches Hugging Face `tokenizers` exactly (tested on
the tiny tokenizer in CI and on Qwen3's with `TOKEN0_MODEL`). Non-ASCII
punctuation counts as letters, so it can split differently.

## BPE

Each piece starts as single-byte tokens. Repeat: find the adjacent pair with
the lowest merge rank (merge table lookup), replace the leftmost occurrence
by the merged token, until no pair merges.

In the kernel, `encode(text, length, out)` writes u32 ids and returns their
count: `pretoken_end` gives each piece's end from the byte-class table
(`byte_class`, 256 bytes built by NASM macros), the piece's bytes become ids
through the byte-to-token table, and `bpe_merge` merges them in place
(quadratic per piece, which is fine for chat-sized input).
`merge_lookup(left, right)` hashes and probes the table as the format
describes. `put_token(id)` prints a token's raw bytes.

## Chat template

`<|im_start|>` + `user\n<message>` + `<|im_end|>` + `\n` + `<|im_start|>` +
`assistant\n`, then with thinking off `<think>` + `\n\n` + `</think>` + `\n\n`.
Generation stops at `<|im_end|>` or `<|endoftext|>`. The kernel builds the
same sequence in `chat_turn`, encoding `user\n` and the message as one text
(the line buffer keeps five bytes in front of the message for the prefix).

## Sources

- [Blood tokenizer](../../host/bpe.blood), [vocabulary loader](../../host/vocabulary.blood)
- [kernel/tokenizer.asm](../../kernel/tokenizer.asm), [kernel/chat.asm](../../kernel/chat.asm), [tests/oracle/token0/bpe.py](../../tests/oracle/token0/bpe.py),
  [host/model_tests.blood](../../host/model_tests.blood), [host/chat_tests.blood](../../host/chat_tests.blood)
