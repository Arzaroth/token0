"""Hugging Face Qwen3 checkpoint to a .t0 file."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from token0 import modelfile
from token0.bpe import Vocab
from token0.hf import load_checkpoint
from token0.modelfile import Layer, Model
from token0.quant import quantize_weights


def build(directory: Path, max_ctx: int = modelfile.DEFAULT_CTX) -> Model:
    config, t, tokenizer = load_checkpoint(directory)
    vocab = Vocab.from_tokenizer_json(tokenizer, config.vocab)
    emb = t["model.embed_tokens.weight"]
    head = t.get("lm_head.weight")
    if head is not None and not np.array_equal(head, emb):
        raise ValueError("lm_head.weight differs from the embedding; token0 needs them tied")

    layers = []
    for i in range(config.n_layers):
        p = f"model.layers.{i}."

        def get(name: str, p: str = p) -> np.ndarray:
            return t[p + name]

        layers.append(
            Layer(
                attn_norm=get("input_layernorm.weight"),
                q_norm=get("self_attn.q_norm.weight"),
                k_norm=get("self_attn.k_norm.weight"),
                ffn_norm=get("post_attention_layernorm.weight"),
                qkv=quantize_weights(
                    np.concatenate([get(f"self_attn.{x}_proj.weight") for x in "qkv"], axis=0)
                ),
                o=quantize_weights(get("self_attn.o_proj.weight")),
                gate_up=quantize_weights(
                    np.concatenate([get("mlp.gate_proj.weight"), get("mlp.up_proj.weight")], 0)
                ),
                down=quantize_weights(get("mlp.down_proj.weight")),
            )
        )
    return Model(
        config=config,
        max_ctx=max_ctx,
        vocab=vocab,
        merge_table=vocab.merge_table(),
        rope=modelfile.rope_table(config.head_dim, config.rope_theta, max_ctx),
        embedding=quantize_weights(emb),
        final_norm=t["model.norm.weight"],
        layers=layers,
    )


def convert(directory: Path, output: Path, max_ctx: int = modelfile.DEFAULT_CTX) -> None:
    modelfile.write(output, build(directory, max_ctx))
