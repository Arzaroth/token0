import numpy as np
import pytest

from token0 import reference
from token0.reference import F32Reference, Reference


def test_exp_is_accurate_and_clamped():
    x = np.linspace(-80, 80, 2001, dtype=np.float32)
    rel = np.abs(reference.exp(x) / np.exp(x.astype(np.float64)) - 1)
    assert rel.max() < 3e-7
    assert reference.exp(np.float32(-1000)) > 0
    assert np.isfinite(reference.exp(np.float32(1000)))


def test_quantised_logits_track_the_float_model(tiny_dir, tiny_model):
    tokens = [5, 17, 300, 42, 99]
    ours = Reference(tiny_model).prefill(tokens)
    exact = F32Reference(tiny_dir).logits(tokens)
    cos = ours @ exact / (np.linalg.norm(ours) * np.linalg.norm(exact))
    assert cos > 0.999
    assert np.argmax(ours) == np.argmax(exact)


def test_generation_is_deterministic_and_varied(tiny_model):
    out = list(Reference(tiny_model).generate([1, 2, 3], 12))
    assert out == list(Reference(tiny_model).generate([1, 2, 3], 12))
    assert len(out) == 12 and len(set(out)) > 3


def test_generation_ends_on_a_stop_token(tiny_model):
    first = next(Reference(tiny_model).generate([1, 2, 3], 5))
    assert list(Reference(tiny_model).generate([1, 2, 3], 5, stop=(first,))) == [first]


def test_reset_restarts_the_sequence(tiny_model):
    ref = Reference(tiny_model)
    a = ref.prefill([7, 8])
    ref.reset()
    assert np.array_equal(a, ref.prefill([7, 8]))


def test_context_limit_and_empty_prompt(tiny_model):
    ref = Reference(tiny_model)
    ref.pos = tiny_model.max_ctx
    with pytest.raises(ValueError, match="context full"):
        ref.step(1)
    with pytest.raises(ValueError, match="no tokens"):
        Reference(tiny_model).prefill([])
