"""Hugging Face checkpoint directories: config.json, tokenizer.json, safetensors."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DTYPES = {"BF16": (np.uint16, 2), "F32": (np.float32, 4), "F16": (np.float16, 2)}


@dataclass(frozen=True)
class Config:
    n_layers: int
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden: int
    vocab: int
    rope_theta: float
    eps: float

    @classmethod
    def from_json(cls, raw: dict) -> Config:
        if raw.get("model_type") != "qwen3":
            raise ValueError(f"not a Qwen3 checkpoint: model_type={raw.get('model_type')!r}")
        if not raw.get("tie_word_embeddings", False):
            raise ValueError("token0 needs tied embeddings (tie_word_embeddings: true)")
        return cls(
            n_layers=raw["num_hidden_layers"],
            dim=raw["hidden_size"],
            n_heads=raw["num_attention_heads"],
            n_kv_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"]),
            hidden=raw["intermediate_size"],
            vocab=raw["vocab_size"],
            rope_theta=float(raw["rope_theta"]),
            eps=float(raw["rms_norm_eps"]),
        )

    def to_json(self) -> dict:
        return {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "num_hidden_layers": self.n_layers,
            "hidden_size": self.dim,
            "num_attention_heads": self.n_heads,
            "num_key_value_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.hidden,
            "vocab_size": self.vocab,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.eps,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
        }


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor of a safetensors file, as float32."""
    data = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8 : 8 + header_len])
    base = 8 + header_len
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype, size = DTYPES[info["dtype"]]
        begin, end = info["data_offsets"]
        arr = np.frombuffer(data, dtype=dtype, count=(end - begin) // size, offset=base + begin)
        arr = bf16_to_f32(arr) if info["dtype"] == "BF16" else arr.astype(np.float32)
        out[name] = arr.reshape(info["shape"])
    return out


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write float32 arrays as a BF16 safetensors file."""
    header: dict[str, dict] = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        blob = f32_to_bf16(arr).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)


def load_checkpoint(directory: Path) -> tuple[Config, dict[str, np.ndarray], dict]:
    config = Config.from_json(json.loads((directory / "config.json").read_text()))
    tensors: dict[str, np.ndarray] = {}
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors file in {directory}")
    for file in files:
        tensors.update(read_safetensors(file))
    tokenizer = json.loads((directory / "tokenizer.json").read_text())
    return config, tensors, tokenizer
