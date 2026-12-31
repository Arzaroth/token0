# Inference

`kernel/forward.asm` runs a block of tokens through the model with the AVX2 kernels
in `kernel/math.asm`. The Blood CLI mirrors those operations in `host/reference.blood`
and `host/quant.blood`. The independent oracle uses NumPy. All of it is float32 with separate multiply and
add (no FMA) in fixed orders, so all three agree bit for bit
(`host/kernel_tests.blood` compares the logit bits of every generated token).

The Blood dot product flips the weight sign bit to shift each signed byte
by 128. It precomputes the correction of -128 times each activation group
once per input vector. Unsigned-by-signed VNNI then gives the signed result
with the same eight lanes and four accumulators as the kernel.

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

A prompt goes through in blocks (`prefill`): every step above runs for each
token of the block, with the matmuls done for the whole block at once and
token `t` of the block at position `pos + t`. Its k and v reach the cache
before attention, which reads positions up to `pos + t` only, so the block
is causal and each token gets the same bits as fed alone.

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
- **Batched matmul** (`matmul_batch` = `quantize_strided` per token +
  `matmat_rows_*`, one loop per block size): each weight block is loaded once
  and dotted against every token of the block. The activations are
  interleaved block by block (`act_q[block][token][32]`, scales
  `act_d[block][token]`), so the tokens sit at fixed offsets. Each output
  element keeps `matvec_rows`' order: the loop walks block `j` of every group
  of four for `j = 0..3` in turn, so a token needs one accumulator register
  instead of four, parks the four partial sums on the stack and adds them as
  `(acc0 + acc1) + (acc2 + acc3)`. One `vmulps` gives the scales of every
  token of a block. The VNNI loop takes activations biased to unsigned
  (`x + 128`, the `0x80` xor in `quantize_strided`) and starts each int32
  lane at `-128 * sum(w)`, which gives the same lane sums as the sign trick
  without the per-token `vpsignb`; it runs 16 tokens a block, the 16th
  accumulator in `ymm23` (EVEX). The AVX2 loop keeps the sign trick and
  stops at 8 (16 registers). A block of one token goes to `matvec_rows`.
- **quantize_act**: max of `|x|` per block, `d = max / 127`,
  `1 / d` (0 when `d` is 0), `vcvtps2dq` (round to nearest even),
  `vpackssdw`, `vpacksswb`, then `vpermd` to undo the per-lane interleave.
- **attend**: keys and values widened from f16 with `vcvtph2ps`; scores, max, `vexp` over the row in chunks of 8 (the scores
  buffer has 8 floats of slack), sequential sum, then the weighted sum of
  values accumulated position by position.
- **forward_batch**: `forward` is the block of one. Embedding rows
  (`dequant_row`), per layer the steps above with one buffer row per token
  (the activation buffers are `PREFILL_MAX` rows deep), the q and k heads
  normalised and rotated in place in the QKV buffer, k and v rounded to f16
  (`vcvtps2ph`, nearest even) into the cache at `pos + t`, attention
  dispatched by kv head (each worker takes every token of its heads), then
  the LM head on the last token only; `pos` advances by the block.
- **prefill**: cuts a prompt into blocks of `prefill_max` (16 with VNNI, 8
  with AVX2). The chat prompt, `prompt=`, `tokens=` and the `bench=` prefill
  all go through it.

## Sources

- [Blood forward pass](../../host/reference.blood), [vector arithmetic](../../host/quant.blood)
- [kernel/forward.asm](../../kernel/forward.asm), [kernel/math.asm](../../kernel/math.asm), [kernel/model.asm](../../kernel/model.asm)
- [tests/oracle/token0/reference.py](../../tests/oracle/token0/reference.py), [tests/oracle/token0/quant.py](../../tests/oracle/token0/quant.py), [host/kernel_tests.blood](../../host/kernel_tests.blood)
