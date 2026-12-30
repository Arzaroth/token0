"""A tiny random Qwen3-shaped checkpoint, so tests never need the real one."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from token0.bpe import SPECIAL_NAMES, bytes_to_unicode, pretokenize
from token0.hf import Config, write_safetensors

QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

CORPUS = b"""The quick brown fox jumps over the lazy dog. A model that boots on bare
metal has no operating system underneath it: the kernel sets up long mode, maps
memory with large pages, wakes every core and streams the weights through the
vector units. It's small, it's fast, and they'll say we're mad to have written
it in assembly. Numbers like 42, 1024 and 3.14159 are split digit by digit!
What is the capital of France? Paris is the capital of France.
    Indented lines, tabs\tand\r\nnewlines\n\nmatter to the tokenizer too.
"""

TINY = Config(
    n_layers=2, dim=256, n_heads=4, n_kv_heads=2, head_dim=64, hidden=512, vocab=512,
    rope_theta=10000.0, eps=1e-6,
)  # fmt: skip


def train_bpe(corpus: bytes, n_tokens: int) -> tuple[list[bytes], list[tuple[bytes, bytes]]]:
    tokens = [bytes([b]) for b in range(256)]
    words = Counter(tuple(bytes([b]) for b in w) for w in pretokenize(corpus))
    merges: list[tuple[bytes, bytes]] = []
    while len(tokens) < n_tokens:
        pairs: Counter[tuple[bytes, bytes]] = Counter()
        for word, count in words.items():
            for a, b in itertools.pairwise(word):
                pairs[(a, b)] += count
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        tokens.append(best[0] + best[1])
        new_words: Counter[tuple[bytes, ...]] = Counter()
        for word, count in words.items():
            out: list[bytes] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                    out.append(best[0] + best[1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new_words[tuple(out)] += count
        words = new_words
    return tokens, merges


def tokenizer_json(tokens: list[bytes], merges: list[tuple[bytes, bytes]]) -> dict:
    m = bytes_to_unicode()

    def s(b: bytes) -> str:
        return "".join(m[c] for c in b)

    first_special = len(tokens)
    return {
        "version": "1.0",
        "added_tokens": [
            {
                "id": first_special + i,
                "content": name,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, name in enumerate(SPECIAL_NAMES)
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN2_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {s(t): i for i, t in enumerate(tokens)},
            "merges": [[s(a), s(b)] for a, b in merges],
        },
    }


def make(directory: Path, seed: int = 0, config: Config = TINY) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tokens, merges = train_bpe(CORPUS, config.vocab - len(SPECIAL_NAMES))
    config = replace(config, vocab=len(tokens) + len(SPECIAL_NAMES))
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_json(tokens, merges)))
    (directory / "config.json").write_text(json.dumps(config.to_json(), indent=2))

    rng = np.random.default_rng(seed)
    c = config

    def mat(rows: int, cols: int) -> np.ndarray:
        return (rng.standard_normal((rows, cols)) / np.sqrt(cols)).astype(np.float32)

    def norm(n: int) -> np.ndarray:
        return (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    emb = 0.05 * rng.standard_normal((c.vocab, c.dim))
    t = {"model.embed_tokens.weight": emb.astype(np.float32)}
    for i in range(c.n_layers):
        p = f"model.layers.{i}."
        t |= {
            p + "input_layernorm.weight": norm(c.dim),
            p + "self_attn.q_proj.weight": mat(c.n_heads * c.head_dim, c.dim),
            p + "self_attn.k_proj.weight": mat(c.n_kv_heads * c.head_dim, c.dim),
            p + "self_attn.v_proj.weight": mat(c.n_kv_heads * c.head_dim, c.dim),
            p + "self_attn.o_proj.weight": mat(c.dim, c.n_heads * c.head_dim),
            p + "self_attn.q_norm.weight": norm(c.head_dim),
            p + "self_attn.k_norm.weight": norm(c.head_dim),
            p + "post_attention_layernorm.weight": norm(c.dim),
            p + "mlp.gate_proj.weight": mat(c.hidden, c.dim),
            p + "mlp.up_proj.weight": mat(c.hidden, c.dim),
            p + "mlp.down_proj.weight": mat(c.dim, c.hidden),
        }
    t["model.norm.weight"] = norm(c.dim)
    write_safetensors(directory / "model.safetensors", t)
