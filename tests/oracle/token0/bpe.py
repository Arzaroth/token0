"""Byte-level BPE as the kernel runs it: byte-class pre-tokenisation, lowest-rank merges."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPECIAL_NAMES = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
EMPTY_SLOT = 0xFFFFFFFF
FIB = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1


def bytes_to_unicode() -> dict[int, str]:
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1)]
    bs += range(ord("®"), ord("ÿ") + 1)
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


@dataclass
class Vocab:
    token_bytes: list[bytes]
    byte_to_tok: list[int]
    merges: dict[tuple[int, int], tuple[int, int]]
    specials: dict[str, int]

    @classmethod
    def from_tokenizer_json(cls, tok: dict, n_vocab: int) -> Vocab:
        model = tok["model"]
        if model["type"] != "BPE":
            raise ValueError(f"unsupported tokenizer model {model['type']}")
        decode = {c: b for b, c in bytes_to_unicode().items()}
        token_bytes = [b""] * n_vocab
        for text, idx in model["vocab"].items():
            token_bytes[idx] = bytes(decode[c] for c in text)
        specials = {}
        for added in tok.get("added_tokens", []):
            token_bytes[added["id"]] = added["content"].encode()
            if added["content"] in SPECIAL_NAMES:
                specials[added["content"]] = added["id"]
        missing = [s for s in SPECIAL_NAMES if s not in specials]
        if missing:
            raise ValueError(f"tokenizer lacks special tokens {missing}")
        byte_map = bytes_to_unicode()
        byte_to_tok = [model["vocab"][byte_map[b]] for b in range(256)]
        merges = {}
        for rank, pair in enumerate(model["merges"]):
            left, right = pair.split(" ") if isinstance(pair, str) else pair
            a, b = model["vocab"][left], model["vocab"][right]
            merges[(a, b)] = (rank, model["vocab"][left + right])
        return cls(token_bytes, byte_to_tok, merges, specials)

    def merge_table(self) -> np.ndarray:
        """Open-addressing hash table: rows of (left, right, rank, result) as uint32."""
        slots = 1024
        while slots < 2 * len(self.merges):
            slots *= 2
        bits = slots.bit_length() - 1
        table = np.full((slots, 4), EMPTY_SLOT, dtype=np.uint32)
        for (a, b), (rank, result) in self.merges.items():
            i = merge_hash(a, b, bits)
            while table[i, 0] != EMPTY_SLOT:
                i = (i + 1) & (slots - 1)
            table[i] = (a, b, rank, result)
        return table


def merge_hash(a: int, b: int, bits: int) -> int:
    return (((a << 32) | b) * FIB & MASK64) >> (64 - bits)


def lookup(table: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    slots = len(table)
    i = merge_hash(a, b, slots.bit_length() - 1)
    while table[i, 0] != EMPTY_SLOT:
        if table[i, 0] == a and table[i, 1] == b:
            return int(table[i, 2]), int(table[i, 3])
        i = (i + 1) & (slots - 1)
    return None


SPACE = 1
NEWLINE = 2
LETTER = 3
DIGIT = 4
OTHER = 5


def byte_class(c: int) -> int:
    if c in (10, 13):
        return NEWLINE
    if c in (9, 11, 12, 32):
        return SPACE
    if 48 <= c <= 57:
        return DIGIT
    if 65 <= c <= 90 or 97 <= c <= 122 or c >= 128:
        return LETTER
    return OTHER


def _is_ws(k: int) -> bool:
    return k in (SPACE, NEWLINE)


def _contraction(text: bytes, i: int) -> int:
    if text[i] != 39 or i + 1 >= len(text):
        return 0
    c = text[i + 1] | 0x20
    if c in b"stmd":
        return 2
    if i + 2 < len(text) and (c, text[i + 2] | 0x20) in ((114, 101), (118, 101), (108, 108)):
        return 3
    return 0


def pretokenize(text: bytes) -> list[bytes]:
    """Split like Qwen2's regex, with Unicode classes approximated per byte."""
    out = []
    i, n = 0, len(text)
    cls = [byte_class(c) for c in text]
    while i < n:
        j = _match(text, cls, i, n)
        out.append(text[i:j])
        i = j
    return out


def _match(text: bytes, cls: list[int], i: int, n: int) -> int:
    k = cls[i]
    length = _contraction(text, i)
    if length:
        return i + length
    if k == LETTER or (k in (SPACE, OTHER) and i + 1 < n and cls[i + 1] == LETTER):
        j = i + 1
        while j < n and cls[j] == LETTER:
            j += 1
        return j
    if k == DIGIT:
        return i + 1
    start = i + 1 if text[i] == 32 and i + 1 < n and cls[i + 1] == OTHER else i
    if cls[start] == OTHER:
        j = start
        while j < n and cls[j] == OTHER:
            j += 1
        while j < n and cls[j] == NEWLINE:
            j += 1
        return j
    j = i
    last_newline = -1
    while j < n and _is_ws(cls[j]):
        if cls[j] == NEWLINE:
            last_newline = j
        j += 1
    if last_newline >= 0:
        return last_newline + 1
    if j == n or j - i == 1:
        return j
    return j - 1


def bpe(table: np.ndarray, ids: list[int]) -> list[int]:
    ids = list(ids)
    while len(ids) > 1:
        best = None
        for p in range(len(ids) - 1):
            hit = lookup(table, ids[p], ids[p + 1])
            if hit and (best is None or hit[0] < best[0]):
                best = (hit[0], hit[1], p)
        if best is None:
            break
        _, result, p = best
        ids[p : p + 2] = [result]
    return ids


def encode(vocab: Vocab, table: np.ndarray, text: bytes) -> list[int]:
    out: list[int] = []
    for piece in pretokenize(text):
        out += bpe(table, [vocab.byte_to_tok[b] for b in piece])
    return out


def decode(vocab: Vocab, ids: list[int]) -> bytes:
    return b"".join(vocab.token_bytes[i] for i in ids)


def chat_prompt(vocab: Vocab, table: np.ndarray, message: bytes, *, think: bool) -> list[int]:
    """One user turn and the opening of the assistant's reply."""
    sp = vocab.specials
    ids = [sp["<|im_start|>"], *encode(vocab, table, b"user\n" + message)]
    ids += [sp["<|im_end|>"], *encode(vocab, table, b"\n")]
    ids += [sp["<|im_start|>"], *encode(vocab, table, b"assistant\n")]
    if not think:
        ids += [sp["<think>"], *encode(vocab, table, b"\n\n"), sp["</think>"]]
        ids += encode(vocab, table, b"\n\n")
    return ids
