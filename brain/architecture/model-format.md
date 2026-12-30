# The .t0 model file

Written by `build/token0 convert` (`host/convert.blood`), read in place by the
kernel. Little-endian; every section starts on a 64-byte boundary.

## Header (4096 bytes)

| Offset | Type | Field |
|---|---|---|
| 0 | 8 bytes | magic `TOKEN0\0\0` |
| 8 | u32, u32 | format version (1), header size (4096) |
| 16 | 8 x u32 | layers, dim, heads, kv heads, head dim, hidden (FFN), vocab, max context |
| 48 | f32, f32 | RoPE theta, RMSNorm epsilon |
| 56 | u32, u32 | log2 of the merge table's slot count, reserved |
| 64 | 11 x u64 | offsets: token index, token bytes, byte-to-token, merge table, RoPE table, embedding values, embedding scales, final norm, first layer; layer stride; file size |
| 152 | 5 x u32 | ids of `<\|endoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>` |
| 176 | 12 x u64 | offsets inside a layer: attn norm, q norm, k norm, FFN norm, QKV values, QKV scales, O values, O scales, gate/up values, gate/up scales, down values, down scales |

Every layer has the same layout; layer `i` starts at `first layer + i * stride`.

## Tables

- **Token index**: `vocab` pairs of u32 (start, length) into the token bytes.
  Token bytes are raw (the GPT-2 byte-to-unicode mapping already undone);
  special tokens hold their text; ids past the tokenizer are empty.
- **Byte-to-token**: 256 u32, the token of each single byte.
- **Merge table**: `2^bits` slots of four u32 (left, right, rank, result).
  Empty slots have left = `0xFFFFFFFF`. Slot = top `bits` bits of
  `((left << 32) | right) * 0x9E3779B97F4A7C15`, linear probing.
- **RoPE table**: `max context` rows of `head_dim / 2` cosines then
  `head_dim / 2` sines, f32, computed in float64 from
  `theta^(-2i / head_dim)`.
- **Norm weights**: f32.

## Q8_0 matrices

A matrix of `rows x cols` is two arrays: `rows * cols` int8 values (row-major),
then `rows * cols / 32` f16 scales (row-major, one per 32-value block).
`cols` is a multiple of 128 so the kernel always processes four blocks at a
time. The scale is `max|w| / 127` rounded to f16, and values are
`round_half_even(w * (1 / scale))` with that rounded scale, clipped to
+-127. A block whose scale would overflow f16 (`max|w|` above about 8.3e6)
is refused by the converter; tiny blocks lose precision to f16 subnormals
or round to a zero scale, which only matters for near-zero rows.

Fused matrices: QKV stacks q (`heads * head_dim` rows), k and v
(`kv heads * head_dim` rows each); gate/up stacks gate then up (`hidden` rows
each). The embedding (`vocab x dim`) is also the LM head.

## Sources

- [Blood converter](../../host/convert.blood), [model reader](../../host/model.blood)
- [tests/oracle/token0/modelfile.py](../../tests/oracle/token0/modelfile.py), [tests/oracle/token0/quant.py](../../tests/oracle/token0/quant.py), [tests/oracle/token0/convert.py](../../tests/oracle/token0/convert.py),
  [tests/oracle/token0/bpe.py](../../tests/oracle/token0/bpe.py)
