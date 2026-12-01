# Inference

`kernel/forward.asm` runs one token through the model with the AVX2 kernels
in `kernel/math.asm`; `src/token0/reference.py` and `src/token0/quant.py` do
the same arithmetic in numpy. All of it is float32 with separate multiply and
add (no FMA) in fixed orders, so the two agree bit for bit
(`tests/test_kernel.py` compares the logit bits of every generated token).

## Per token

1. `x` = embedding row of the token, dequantised (`int8 * f16 scale`).
2. Per layer:
   - `qkv = QKV @ rmsnorm(x, attn_norm)`; split into q, k, v heads.
   - Each q and k head: `rmsnorm(head, q_norm / k_norm)`, then RoPE
     (rotate-half: `x1*cos - x2*sin`, `x2*cos + x1*sin`) from the table row
     of the position.
   - k and v go to the cache as f16; attention per q head over kv head
     `h / (heads / kv heads)`: scores `lane_sum(q * k) * (1 / sqrt(head_dim))`,
     softmax (max, exp, sequential sum, multiply by `1 / sum`), output
     accumulated over positions in order.
   - `x += O @ attention`; `gu = GateUp @ rmsnorm(x, ffn_norm)`;
     `x += Down @ (silu(gate) * up)` with `silu(g) = g / (1 + exp(-g))`.
3. `logits = Embedding @ rmsnorm(x, final_norm)`; greedy takes the first
   maximum. Only for tokens whose logits are read: the last prompt token and
   each generated one (`forward` takes the flag in `rsi`).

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

## Kernel side

- **State** (`kernel/model.asm`): the header's dimensions and absolute
  pointers into module 0 live in the BSS; `layer_field(layer, field)` gives
  the address of a layer's tensor. `model_init` allocates `x`, `xb`, `qkv`,
  `att`, `gate/up`, `h`, `logits`, the int8 activation buffer and its scales,
  the scores row, and the KV caches.
- **KV cache**: f16, `[layer][kv head][position][head_dim]`, so attention
  streams one contiguous run per kv head. Context = `ctx=` or 2048, capped by
  the file's RoPE table. Qwen3-0.6B at 2048 takes 224 MiB for both caches.
- **Matmul** (`matmul` = `quantize_act` + `matvec_rows`, which jumps to
  the AVX2 or the VNNI loop picked at boot, see
  [performance](performance.md)): rows
  `[first, end)` so the work can be split across cores. Per group of four
  blocks the four scales `f16(w) * x` are computed at once (`vcvtph2ps`),
  then per block `vpsignb` (x takes w's sign), `vpabsb`, `vpmaddubsw`,
  `vpmaddwd` with ones, `vcvtdq2ps`, `vmulps` by the broadcast scale,
  `vaddps` into accumulator `ymm0..3`.
- **quantize_act**: max of `|x|` per block, `d = max / 127`,
  `1 / d` (0 when `d` is 0), `vcvtps2dq` (round to nearest even),
  `vpackssdw`, `vpacksswb`, then `vpermd` to undo the per-lane interleave.
- **attend**: keys and values widened from f16 with `vcvtph2ps`; scores, max, `vexp` over the row in chunks of 8 (the scores
  buffer has 8 floats of slack), sequential sum, then the weighted sum of
  values accumulated position by position.
- **forward**: embedding row (`dequant_row`), per layer the steps above, the
  q and k heads normalised and rotated in place in the QKV buffer, k and v
  rounded to f16 (`vcvtps2ph`, nearest even) into the cache at `pos`, then the LM head; `pos` advances.

## Sources

- `kernel/forward.asm`, `kernel/math.asm`, `kernel/model.asm`
- `src/token0/reference.py`, `src/token0/quant.py`, `tests/test_kernel.py`
