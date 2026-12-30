"""The oracle: Qwen3 forward passes in numpy.

`Reference` repeats the kernel's arithmetic exactly (see quant.py for the
matmul); `F32Reference` runs the original checkpoint in float64 to measure
what quantisation costs.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from token0.hf import load_checkpoint
from token0.modelfile import Model
from token0.quant import F32, lane_sum, matvec

EXP_LO = F32(-87.0)
EXP_HI = F32(88.0)
LOG2E = F32(1.44269504088896341)
LN2_HI = F32(0.693359375)
LN2_LO = F32(-2.12194440e-4)
EXP_POLY = tuple(
    F32(c)
    for c in (1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2,
              1.6666665459e-1, 5.0000001201e-1)
)  # fmt: skip


def exp(x: np.ndarray) -> np.ndarray:
    """float32 exp: Cody-Waite reduction and a degree-7 polynomial, no FMA."""
    x = np.minimum(np.maximum(np.asarray(x, dtype=F32), EXP_LO), EXP_HI)
    n = np.rint(x * LOG2E)
    r = (x - n * LN2_HI) - n * LN2_LO
    p = EXP_POLY[0]
    for c in EXP_POLY[1:]:
        p = p * r + c
    y = (p * (r * r) + r) + F32(1)
    scale = ((n.astype(np.int32) + 127) << 23).view(F32)
    return y * scale


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ss = lane_sum(x * x)
    r = F32(1) / np.sqrt(ss / F32(x.shape[-1]) + F32(eps))
    return (x * r) * w


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def silu_mul(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    return (g / (F32(1) + exp(-g))) * u


class Reference:
    def __init__(self, model: Model) -> None:
        self.m = model
        c = model.config
        self.k_cache = np.zeros((c.n_layers, model.max_ctx, c.n_kv_heads, c.head_dim), np.float16)
        self.v_cache = np.zeros_like(self.k_cache)
        self.pos = 0
        self.scale = F32(1) / np.sqrt(F32(c.head_dim))

    def reset(self) -> None:
        self.pos = 0

    def step(self, token: int) -> np.ndarray:
        """Feed one token, return the logits for the next one."""
        m, c = self.m, self.m.config
        if self.pos >= m.max_ctx:
            raise ValueError(f"context full ({m.max_ctx} tokens)")
        hd, nh, nkv = c.head_dim, c.n_heads, c.n_kv_heads
        cos, sin = m.rope[self.pos]
        x = m.embedding.row(token)
        t = self.pos + 1
        for li, layer in enumerate(m.layers):
            qkv = matvec(layer.qkv, rmsnorm(x, layer.attn_norm, c.eps))
            q = qkv[: nh * hd].reshape(nh, hd)
            k = qkv[nh * hd : (nh + nkv) * hd].reshape(nkv, hd)
            v = qkv[(nh + nkv) * hd :].reshape(nkv, hd)
            q = np.stack([rope(rmsnorm(h, layer.q_norm, c.eps), cos, sin) for h in q])
            k = np.stack([rope(rmsnorm(h, layer.k_norm, c.eps), cos, sin) for h in k])
            self.k_cache[li, self.pos] = k
            self.v_cache[li, self.pos] = v
            att = np.empty((nh, hd), F32)
            for h in range(nh):
                kv = h // (nh // nkv)
                keys = self.k_cache[li, :t, kv].astype(F32)
                scores = np.array([lane_sum(q[h] * key) for key in keys], F32) * self.scale
                e = exp(scores - scores.max())
                inv = F32(1) / np.cumsum(e, dtype=F32)[-1]
                w = e * inv
                att[h] = np.cumsum(
                    w[:, None] * self.v_cache[li, :t, kv].astype(F32), axis=0, dtype=F32
                )[-1]
            x = x + matvec(layer.o, att.reshape(-1))
            gu = matvec(layer.gate_up, rmsnorm(x, layer.ffn_norm, c.eps))
            x = x + matvec(layer.down, silu_mul(gu[: c.hidden], gu[c.hidden :]))
        self.pos += 1
        return matvec(m.embedding, rmsnorm(x, m.final_norm, c.eps))

    def prefill(self, tokens: list[int]) -> np.ndarray:
        logits = None
        for tok in tokens:
            logits = self.step(tok)
        if logits is None:
            raise ValueError("no tokens to feed")
        return logits

    def generate(self, prompt: list[int], n: int, stop: tuple[int, ...] = ()) -> Iterator[int]:
        """Greedy decoding: yields up to n tokens, ending after a stop token."""
        logits = self.prefill(prompt)
        for i in range(n):
            tok = int(np.argmax(logits))
            yield tok
            if tok in stop or i == n - 1:
                return
            logits = self.step(tok)


class F32Reference:
    """Plain float64 forward pass over the original checkpoint, no cache."""

    def __init__(self, directory: Path) -> None:
        self.config, self.t, _ = load_checkpoint(directory)

    def logits(self, tokens: list[int]) -> np.ndarray:
        c, t = self.config, {k: v.astype(np.float64) for k, v in self.t.items()}
        hd, nh, nkv, n = c.head_dim, c.n_heads, c.n_kv_heads, len(tokens)

        def norm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
            return x / np.sqrt((x * x).mean(-1, keepdims=True) + c.eps) * w

        inv_freq = c.rope_theta ** (-np.arange(hd // 2) * 2 / hd)
        ang = np.arange(n)[:, None] * inv_freq
        cos, sin = np.cos(ang)[:, None], np.sin(ang)[:, None]

        def rot(x: np.ndarray) -> np.ndarray:
            x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
            return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

        emb = t["model.embed_tokens.weight"]
        x = emb[tokens]
        mask = np.triu(np.full((n, n), -np.inf), 1)
        for i in range(c.n_layers):
            p = f"model.layers.{i}."
            h = norm(x, t[p + "input_layernorm.weight"])
            q = (h @ t[p + "self_attn.q_proj.weight"].T).reshape(n, nh, hd)
            k = (h @ t[p + "self_attn.k_proj.weight"].T).reshape(n, nkv, hd)
            v = (h @ t[p + "self_attn.v_proj.weight"].T).reshape(n, nkv, hd)
            q = rot(norm(q, t[p + "self_attn.q_norm.weight"]))
            k = rot(norm(k, t[p + "self_attn.k_norm.weight"]))
            rep = nh // nkv
            k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
            s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            att = np.einsum("hqk,khd->qhd", s, v).reshape(n, nh * hd)
            x = x + att @ t[p + "self_attn.o_proj.weight"].T
            h = norm(x, t[p + "post_attention_layernorm.weight"])
            g = h @ t[p + "mlp.gate_proj.weight"].T
            u = h @ t[p + "mlp.up_proj.weight"].T
            x = x + (g / (1 + np.exp(-g)) * u) @ t[p + "mlp.down_proj.weight"].T
        return norm(x, t["model.norm.weight"])[-1] @ emb.T
