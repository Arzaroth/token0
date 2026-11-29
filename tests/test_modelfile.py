import numpy as np
import pytest

from token0 import modelfile


def test_round_trip(tiny_model, tiny_model_path, tmp_path):
    copy = tmp_path / "copy.t0"
    modelfile.write(copy, tiny_model)
    assert copy.read_bytes() == tiny_model_path.read_bytes()
    again = modelfile.read(copy)
    assert again.config == tiny_model.config
    assert again.vocab.merges == tiny_model.vocab.merges
    assert np.array_equal(again.layers[1].down.q, tiny_model.layers[1].down.q)


def test_header_offsets_are_aligned(tiny_model_path):
    head = tiny_model_path.read_bytes()[: modelfile.HEADER_SIZE]
    offsets = modelfile.OFFSETS.unpack_from(head, modelfile.OFFSETS_AT)
    layer = modelfile.LAYER.unpack_from(head, modelfile.LAYER_AT)
    assert all(o % modelfile.ALIGN == 0 for o in offsets[:-1] + layer)


def test_rope_table_starts_at_identity(tiny_model):
    cos, sin = tiny_model.rope[0]
    assert np.all(cos == 1) and np.all(sin == 0)


@pytest.mark.parametrize(
    ("offset", "value", "error"),
    [(0, b"NOTAMODL", "not a token0 model"), (8, b"\x63\0\0\0", "format version 99")],
)
def test_bad_header_is_refused(tiny_model_path, tmp_path, offset, value, error):
    data = bytearray(tiny_model_path.read_bytes())
    data[offset : offset + len(value)] = value
    bad = tmp_path / "bad.t0"
    bad.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=error):
        modelfile.read(bad)


def test_truncated_file_is_refused(tiny_model_path, tmp_path):
    bad = tmp_path / "short.t0"
    bad.write_bytes(tiny_model_path.read_bytes()[:-64])
    with pytest.raises(ValueError, match="its header says"):
        modelfile.read(bad)


def test_layers_must_share_a_layout(tiny_model, tmp_path):
    from dataclasses import replace

    layers = list(tiny_model.layers)
    layers[1] = replace(layers[1], q_norm=np.ones(8, np.float32))
    with pytest.raises(AssertionError, match="one layout"):
        modelfile.write(tmp_path / "x.t0", replace(tiny_model, layers=layers))
