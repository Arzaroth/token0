import numpy as np
import pytest

from token0.quant import BLOCK, lane_sum, matvec, quantize_activations, quantize_weights


def test_weights_round_trip_within_half_a_step():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((8, 256)).astype(np.float32)
    q = quantize_weights(w)
    step = q.d.astype(np.float32).repeat(BLOCK, axis=1)
    assert np.all(np.abs(q.dequantize() - w) <= step * 0.5 + 1e-3)
    assert np.array_equal(q.row(3), q.dequantize()[3])


def test_zero_blocks_quantise_to_zero():
    q = quantize_weights(np.zeros((1, 128), np.float32))
    assert not q.q.any() and not q.d.any()
    xq, xd = quantize_activations(np.zeros(64, np.float32))
    assert not xq.any() and not xd.any()


def test_scale_overflow_is_refused():
    w = np.zeros((1, 128), np.float32)
    w[0, 5] = 1e7
    with pytest.raises(ValueError, match="too large for an f16 scale"):
        quantize_weights(w)


def test_columns_must_fill_four_blocks():
    with pytest.raises(ValueError, match="multiple of 128"):
        quantize_weights(np.zeros((1, 96), np.float32))


def test_matvec_matches_float_product():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((16, 512)).astype(np.float32)
    x = rng.standard_normal(512).astype(np.float32)
    got = matvec(quantize_weights(w), x)
    assert got.dtype == np.float32
    assert np.allclose(got, w @ x, rtol=0.05, atol=0.5)


def test_lane_sum_is_sequential_per_lane():
    x = np.arange(32, dtype=np.float32)
    assert lane_sum(x) == np.float32(x.sum())
