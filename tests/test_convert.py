import json
import shutil

import pytest

from token0.convert import build
from token0.hf import Config, read_safetensors, write_safetensors


def copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_untied_head_is_refused(tiny_dir, tmp_path):
    d = copy(tiny_dir, tmp_path / "m")
    t = read_safetensors(d / "model.safetensors")
    t["lm_head.weight"] = t["model.embed_tokens.weight"] * 2
    write_safetensors(d / "model.safetensors", t)
    with pytest.raises(ValueError, match="differs from the embedding"):
        build(d)


def test_tied_head_copy_is_accepted(tiny_dir, tmp_path):
    d = copy(tiny_dir, tmp_path / "m")
    t = read_safetensors(d / "model.safetensors")
    t["lm_head.weight"] = t["model.embed_tokens.weight"]
    write_safetensors(d / "model.safetensors", t)
    assert build(d, 16).max_ctx == 16


@pytest.mark.parametrize(
    ("patch", "error"),
    [({"model_type": "llama"}, "not a Qwen3"), ({"tie_word_embeddings": False}, "tied")],
)
def test_config_is_checked(tiny_dir, patch, error):
    raw = json.loads((tiny_dir / "config.json").read_text()) | patch
    with pytest.raises(ValueError, match=error):
        Config.from_json(raw)


def test_head_dim_defaults_from_hidden_size(tiny_dir):
    raw = json.loads((tiny_dir / "config.json").read_text())
    del raw["head_dim"]
    assert Config.from_json(raw).head_dim == raw["hidden_size"] // raw["num_attention_heads"]


def test_missing_weights_are_reported(tiny_dir, tmp_path):
    d = copy(tiny_dir, tmp_path / "m")
    (d / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        build(d)


def test_f32_and_f16_tensors_are_read(tmp_path):
    import struct

    import numpy as np

    header = {
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
        "__metadata__": {"format": "pt"},
    }
    raw = json.dumps(header).encode()
    body = np.array([1.5, -2], np.float32).tobytes() + np.array([0.5, 4], np.float16).tobytes()
    path = tmp_path / "x.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + body)
    t = read_safetensors(path)
    assert t["a"].tolist() == [1.5, -2] and t["b"].tolist() == [0.5, 4]
