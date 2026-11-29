# Inference

The kernel side lands with M2; the arithmetic it must reproduce is fixed now
by the reference (`src/token0/reference.py`, `src/token0/quant.py`). All of it
is float32 with separate multiply and add (no FMA), so numpy can repeat it bit
for bit.

## Per token

1. `x` = embedding row of the token, dequantised (`int8 * f16 scale`).
2. Per layer:
   - `qkv = QKV @ rmsnorm(x, attn_norm)`; split into q, k, v heads.
   - Each q and k head: `rmsnorm(head, q_norm / k_norm)`, then RoPE
     (rotate-half: `x1*cos - x2*sin`, `x2*cos + x1*sin`) from the table row
     of the position.
   - k and v go to the cache; attention per q head over kv head
     `h / (heads / kv heads)`: scores `lane_sum(q * k) * (1 / sqrt(head_dim))`,
     softmax (max, exp, sequential sum, multiply by `1 / sum`), output
     accumulated over positions in order.
   - `x += O @ attention`; `gu = GateUp @ rmsnorm(x, ffn_norm)`;
     `x += Down @ (silu(gate) * up)` with `silu(g) = g / (1 + exp(-g))`.
3. `logits = Embedding @ rmsnorm(x, final_norm)`; greedy takes the first
   maximum.

## Building blocks

- **Matmul** (`quant.matvec`): `x` is quantised per 32-value block (scale
  `max|x| / 127`, values `rint(x * (1 / scale))`). Per block, eight int32
  lane sums of four products, converted to float, times
  `weight scale * activation scale`, added into accumulator `block mod 4`.
  Result: `(acc0 + acc1) + (acc2 + acc3)`, then the horizontal sum
  `((l0+l4) + (l2+l6)) + ((l1+l5) + (l3+l7))`.
- **lane_sum**: eight sequential lane accumulators over the vector, then the
  same horizontal sum. Used by RMSNorm and attention scores.
- **RMSNorm**: `r = 1 / sqrt(lane_sum(x*x) / n + eps)`, `out = (x * r) * w`.
- **exp**: clamp to [-87, 88], `n = rint(x * log2 e)`, Cody-Waite reduction
  with `ln 2` split in two, Cephes' degree-7 polynomial, `* 2^n` built from
  the exponent bits.

## Sources

- `src/token0/reference.py`, `src/token0/quant.py`
