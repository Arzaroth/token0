"""The .t0 model file: one header, then every table at a 64-byte aligned offset.

The kernel reads this layout in place (kernel/model.asm); both sides change
together and bump VERSION.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from token0.bpe import SPECIAL_NAMES, Vocab
from token0.hf import Config
from token0.quant import BLOCK, Q8Matrix

MAGIC = b"TOKEN0\0\0"
VERSION = 1
HEADER_SIZE = 4096
ALIGN = 64
DEFAULT_CTX = 4096

DIMS = struct.Struct("<8sII8IffII")
OFFSETS = struct.Struct("<11Q")
SPECIALS = struct.Struct("<5I")
LAYER = struct.Struct("<12Q")
OFFSETS_AT = DIMS.size
SPECIALS_AT = OFFSETS_AT + OFFSETS.size
LAYER_AT = 176

LAYER_FIELDS = (
    "attn_norm", "q_norm", "k_norm", "ffn_norm",
    "qkv_q", "qkv_d", "o_q", "o_d", "gate_up_q", "gate_up_d", "down_q", "down_d",
)  # fmt: skip


@dataclass
class Layer:
    attn_norm: np.ndarray
    q_norm: np.ndarray
    k_norm: np.ndarray
    ffn_norm: np.ndarray
    qkv: Q8Matrix
    o: Q8Matrix
    gate_up: Q8Matrix
    down: Q8Matrix


@dataclass
class Model:
    config: Config
    max_ctx: int
    vocab: Vocab
    merge_table: np.ndarray
    rope: np.ndarray  # float32 [max_ctx, 2, head_dim / 2]: cos then sin
    embedding: Q8Matrix
    final_norm: np.ndarray
    layers: list[Layer]


def rope_table(head_dim: int, theta: float, max_ctx: int) -> np.ndarray:
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(half, dtype=np.float64) * 2 / head_dim)
    angles = np.arange(max_ctx, dtype=np.float64)[:, None] * inv_freq[None, :]
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


class _Writer:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.size = HEADER_SIZE

    def add(self, data: bytes | np.ndarray) -> int:
        blob = data.tobytes() if isinstance(data, np.ndarray) else data
        pad = -self.size % ALIGN
        if pad:
            self.chunks.append(b"\0" * pad)
            self.size += pad
        offset = self.size
        self.chunks.append(blob)
        self.size += len(blob)
        return offset


def write(path: Path, model: Model) -> None:
    c = model.config
    w = _Writer()
    tb = model.vocab.token_bytes
    lengths = np.array([len(b) for b in tb], dtype=np.uint32)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.uint32)
    off_index = w.add(np.stack([starts, lengths], axis=1))
    off_bytes = w.add(b"".join(tb))
    off_byte_to_tok = w.add(np.array(model.vocab.byte_to_tok, dtype=np.uint32))
    off_merges = w.add(model.merge_table)
    off_rope = w.add(model.rope)
    off_emb_q = w.add(model.embedding.q)
    off_emb_d = w.add(model.embedding.d)
    off_final = w.add(model.final_norm.astype(np.float32))

    rel: list[int] = []
    off_layers = 0
    stride = 0
    for i, layer in enumerate(model.layers):
        start = w.add(b"")
        parts = [
            layer.attn_norm, layer.q_norm, layer.k_norm, layer.ffn_norm,
            layer.qkv.q, layer.qkv.d, layer.o.q, layer.o.d,
            layer.gate_up.q, layer.gate_up.d, layer.down.q, layer.down.d,
        ]  # fmt: skip
        offsets = [w.add(np.ascontiguousarray(p)) - start for p in parts]
        end = w.add(b"")
        if i == 0:
            off_layers, rel, stride = start, offsets, end - start
        elif offsets != rel or start != off_layers + i * stride:
            raise AssertionError("layers must share one layout")

    header = bytearray(HEADER_SIZE)
    DIMS.pack_into(
        header, 0, MAGIC, VERSION, HEADER_SIZE,
        c.n_layers, c.dim, c.n_heads, c.n_kv_heads, c.head_dim, c.hidden,
        len(tb), model.max_ctx, c.rope_theta, c.eps,
        len(model.merge_table).bit_length() - 1, 0,
    )  # fmt: skip
    OFFSETS.pack_into(
        header, OFFSETS_AT, off_index, off_bytes, off_byte_to_tok, off_merges, off_rope,
        off_emb_q, off_emb_d, off_final, off_layers, stride, w.size,
    )  # fmt: skip
    SPECIALS.pack_into(header, SPECIALS_AT, *(model.vocab.specials[s] for s in SPECIAL_NAMES))
    LAYER.pack_into(header, LAYER_AT, *rel)
    with path.open("wb") as f:
        f.write(header)
        for chunk in w.chunks:
            f.write(chunk)


def read(path: Path) -> Model:
    data = np.memmap(path, dtype=np.uint8, mode="r")
    head = bytes(data[:HEADER_SIZE])
    fields = DIMS.unpack_from(head, 0)
    magic, version = fields[0], fields[1]
    if magic != MAGIC:
        raise ValueError(f"{path} is not a token0 model file")
    if version != VERSION:
        raise ValueError(f"{path} is format version {version}, this build reads {VERSION}")
    n_layers, dim, n_heads, n_kv, head_dim, hidden, vocab_n, max_ctx = fields[3:11]
    theta, eps, merge_bits = fields[11], fields[12], fields[13]
    (o_index, o_bytes, o_b2t, o_merges, o_rope, o_eq, o_ed, o_final, o_layers, stride, size) = (
        OFFSETS.unpack_from(head, OFFSETS_AT)
    )
    if size != len(data):
        raise ValueError(f"{path} is {len(data)} bytes, its header says {size}")
    specials = dict(zip(SPECIAL_NAMES, SPECIALS.unpack_from(head, SPECIALS_AT), strict=True))
    rel = dict(zip(LAYER_FIELDS, LAYER.unpack_from(head, LAYER_AT), strict=True))
    config = Config(n_layers, dim, n_heads, n_kv, head_dim, hidden, vocab_n, theta, eps)

    def arr(offset: int, dtype, shape) -> np.ndarray:
        count = int(np.prod(shape))
        return np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)

    def q8(offset_q: int, offset_d: int, rows: int, cols: int) -> Q8Matrix:
        return Q8Matrix(
            arr(offset_q, np.int8, (rows, cols)), arr(offset_d, np.float16, (rows, cols // BLOCK))
        )

    index = arr(o_index, np.uint32, (vocab_n, 2))
    blob = bytes(data[o_bytes : o_bytes + int(index[:, 1].sum())])
    token_bytes = [blob[s : s + n] for s, n in index.tolist()]
    byte_to_tok = arr(o_b2t, np.uint32, (256,)).tolist()
    table = arr(o_merges, np.uint32, (1 << merge_bits, 4))
    merges = {(int(a), int(b)): (int(r), int(m)) for a, b, r, m in table[table[:, 0] != 0xFFFFFFFF]}
    vocab = Vocab(token_bytes, byte_to_tok, merges, specials)

    q_rows = (n_heads + 2 * n_kv) * head_dim
    layers = []
    for i in range(n_layers):
        base = o_layers + i * stride

        def at(name: str, base: int = base) -> int:
            return base + rel[name]

        layers.append(
            Layer(
                attn_norm=arr(at("attn_norm"), np.float32, (dim,)),
                q_norm=arr(at("q_norm"), np.float32, (head_dim,)),
                k_norm=arr(at("k_norm"), np.float32, (head_dim,)),
                ffn_norm=arr(at("ffn_norm"), np.float32, (dim,)),
                qkv=q8(at("qkv_q"), at("qkv_d"), q_rows, dim),
                o=q8(at("o_q"), at("o_d"), dim, n_heads * head_dim),
                gate_up=q8(at("gate_up_q"), at("gate_up_d"), 2 * hidden, dim),
                down=q8(at("down_q"), at("down_d"), dim, hidden),
            )
        )
    return Model(
        config=config,
        max_ctx=max_ctx,
        vocab=vocab,
        merge_table=table,
        rope=arr(o_rope, np.float32, (max_ctx, 2, head_dim // 2)),
        embedding=q8(o_eq, o_ed, vocab_n, dim),
        final_norm=arr(o_final, np.float32, (dim,)),
        layers=layers,
    )
