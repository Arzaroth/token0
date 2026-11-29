# Tokenizer

Byte-level BPE, implemented in Python today (`src/token0/bpe.py`) exactly as
the kernel will run it (M3), against the tables in the `.t0` file.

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

On ASCII text the split matches Hugging Face `tokenizers` exactly (tested on
the tiny tokenizer in CI and on Qwen3's with `TOKEN0_HF_DIR`). Non-ASCII
punctuation counts as letters, so it can split differently.

## BPE

Each piece starts as single-byte tokens. Repeat: find the adjacent pair with
the lowest merge rank (merge table lookup), replace the leftmost occurrence
by the merged token, until no pair merges.

## Chat template

`<|im_start|>` + `user\n<message>` + `<|im_end|>` + `\n` + `<|im_start|>` +
`assistant\n`, then with thinking off `<think>` + `\n\n` + `</think>` + `\n\n`.
Generation stops at `<|im_end|>` or `<|endoftext|>`.

## Sources

- `src/token0/bpe.py`, `tests/test_bpe.py`
