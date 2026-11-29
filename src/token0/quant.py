"""Q8_0 weights and int8 activations, computed the way the kernel computes them.

Every function here is exact float32 arithmetic in a fixed order, so the kernel
and the reference agree bit for bit. The matmul mirrors the AVX2 loop: per
32-value block, eight int32 lane sums (four products each), converted to float,
scaled by weight scale * activation scale, added into one of four accumulators
(block index mod 4), then (acc0 + acc1) + (acc2 + acc3) and a fixed horizontal
sum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BLOCK = 32
LANES = 8
F32 = np.float32


@dataclass
class Q8Matrix:
    q: np.ndarray  # int8 [rows, cols]
    d: np.ndarray  # float16 [rows, cols / 32]

    @property
    def shape(self) -> tuple[int, int]:
        return self.q.shape

    def dequantize(self) -> np.ndarray:
        rows, cols = self.q.shape
        blocks = self.q.reshape(rows, cols // BLOCK, BLOCK).astype(F32)
        return (blocks * self.d.astype(F32)[:, :, None]).reshape(rows, cols)

    def row(self, i: int) -> np.ndarray:
        q = self.q[i].reshape(-1, BLOCK).astype(F32)
        return (q * self.d[i].astype(F32)[:, None]).reshape(-1)


def quantize_weights(w: np.ndarray) -> Q8Matrix:
    """Q8_0 with the scale rounded to f16 before the values are divided by it."""
    w = np.asarray(w, dtype=F32)
    rows, cols = w.shape
    if cols % (4 * BLOCK):
        raise ValueError(f"columns ({cols}) must be a multiple of {4 * BLOCK}")
    blocks = w.reshape(rows, cols // BLOCK, BLOCK)
    amax = np.abs(blocks).max(axis=2)
    with np.errstate(over="ignore"):
        d16 = (amax / F32(127)).astype(np.float16)
    if not np.isfinite(d16).all():
        raise ValueError("a weight block is too large for an f16 scale (max |w| > 8.3e6)")
    d = d16.astype(F32)
    inv = np.divide(F32(1), d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.rint(blocks * inv[:, :, None]), -127, 127).astype(np.int8)
    return Q8Matrix(q.reshape(rows, cols), d16)


def quantize_activations(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int8 values and f32 scales per 32-value block, as the kernel does it."""
    blocks = np.asarray(x, dtype=F32).reshape(-1, BLOCK)
    amax = np.abs(blocks).max(axis=1)
    d = amax / F32(127)
    inv = np.divide(F32(1), d, out=np.zeros_like(d), where=d != 0)
    q = np.rint(blocks * inv[:, None]).astype(np.int8)
    return q.reshape(-1), d


def hsum8(v: np.ndarray) -> np.ndarray:
    """Horizontal sum over the last axis of 8 lanes, in the kernel's order."""
    a = v[..., 0:4] + v[..., 4:8]
    b = a[..., 0:2] + a[..., 2:4]
    return b[..., 0] + b[..., 1]


def matvec(w: Q8Matrix, x: np.ndarray) -> np.ndarray:
    """W @ x with x quantised to int8 first; float32 result per row."""
    xq, xd = quantize_activations(x)
    rows, cols = w.shape
    nb = cols // BLOCK
    prod = w.q.reshape(rows, nb, LANES, 4).astype(np.int32) * xq.reshape(nb, LANES, 4)
    lanes = prod.sum(axis=3, dtype=np.int32).astype(F32)
    scale = w.d.astype(F32) * xd[None, :]
    terms = lanes * scale[:, :, None]
    acc = np.cumsum(terms.reshape(rows, nb // 4, 4, LANES), axis=1, dtype=F32)[:, -1]
    total = (acc[:, 0] + acc[:, 1]) + (acc[:, 2] + acc[:, 3])
    return hsum8(total)


def lane_sum(x: np.ndarray) -> F32:
    """Sum of a vector whose length is a multiple of 8, in 8 sequential lanes."""
    acc = np.cumsum(np.asarray(x, dtype=F32).reshape(-1, LANES), axis=0, dtype=F32)[-1]
    return hsum8(acc)
