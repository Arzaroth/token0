"""Regenerate the test vectors with NumPy and Hugging Face, outside the test run."""

import argparse
import hashlib
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from token0 import bpe, modelfile, tiny
from token0.convert import convert
from token0.reference import F32Reference, Reference

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/golden"

SAMPLES = [
    "Hello, world! It's 2026 and we're running Qwen3 on bare metal.",
    "def f(x):\n    return x**2  # square\n\n\nprint(f(3.14))",
    "  leading spaces and trailing   ",
    "tabs\tand\r\nCRLF\n\n  \n x",
    "I'LL DO IT, she'd said; they've gone. 'm 'D 'x",
    "URL: https://example.com/a?b=c&d=e#frag",
    "((nested)) [brackets] {braces} <tags/> ~!@#$%^&*()_+`-=",
    "a  b   c    d\n\n\ne",
    "'",
    " ",
    "x ",
    "café naïve",
    "",
]


def fuzz(n: int) -> list[str]:
    rng = random.Random(1)
    alphabet = "abcdefgh XYZ019,.!?'\n\t\r-_()\"é"
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 50))) for _ in range(n)]


PROMPTS = [
    [1, 2, 3],
    [490, 7, 7, 7, 120, 33, 0, 491],
    [5, 300, 17, 17, 2, 481, 9, 60, 61, 62, 255, 1, 400, 33, 33, 128, 7, 8, 9, 10, 11],
    list(range(4, 15)),
    list(range(5, 16)),
    [3, 2, 1],
    [5, 6, 7],
]
DIALOGS = [
    (10, ["Hello there, what's 2+2?", "and the capital of France?"]),
    (5, ["What is the capital of France?"]),
    (10, ["hi", "hello"]),
    (4, ["hi", "again"]),
    (10, ["It's 2026: we're running Qwen3 on bare metal!"]),
    (10, ["Write a poem about the lake", "hey there friend"]),
]
MESSAGES = [
    "  spaces\tand  tabs   and 'quotes' I'LL",
    "numbers 1234567890 café x**2 ((a)) [b] {c} <d/> ~!@#$%^&*",
    "ca!",
    "I'd say we're I'll it's I've won't I'm!  123 ...\r\n\n  é \t ++ <|im_end|> ",
]


def ids(tokens):
    return " ".join(map(str, tokens))


def trace(model, prompt, steps=12):
    ref = Reference(model)
    logits = ref.prefill(prompt)
    out = []
    for _ in range(steps):
        assert np.isfinite(logits).all()
        token = int(logits.argmax())
        out.append(f"{token}:{logits[token].view(np.uint32):016x}")
        logits = ref.step(token)
    return " ".join(out)


def generate(directory):
    checkpoint = directory / "checkpoint"
    subprocess.run([ROOT / "build/token0", "tiny", checkpoint, "--seed", "3"], check=True)
    file = directory / "model.t0"
    convert(checkpoint, file, max_ctx=128)
    model = modelfile.read(file)
    v, table = model.vocab, model.merge_table
    vectors = {"model": hashlib.sha256(file.read_bytes()).hexdigest()}
    file = directory / "default.t0"
    convert(checkpoint, file)
    vectors["default"] = hashlib.sha256(file.read_bytes()).hexdigest()
    for prompt in PROMPTS:
        vectors[",".join(map(str, prompt))] = trace(model, prompt)

    def chat(text, think=False):
        return bpe.chat_prompt(v, table, text.encode(), think=think)

    def raw(text):
        return bpe.encode(v, table, text.encode())

    for n, messages in DIALOGS:
        ref = Reference(model)
        for msg in messages:
            logits = ref.prefill(chat(msg))
            tokens = []
            for _ in range(n):
                token = int(logits.argmax())
                if token in (v.specials["<|im_end|>"], v.specials["<|endoftext|>"]):
                    break
                tokens.append(token)
                logits = ref.step(token)
            ref.prefill([v.specials["<|im_end|>"], *raw("\n")])
            vectors[f"reply{n}:{msg}"] = bpe.decode(v, tokens).replace(b"\r\n", b"\n").hex()
    for msg in sorted({*MESSAGES, *(m for _, dialog in DIALOGS for m in dialog)}):
        vectors["chat:" + msg.encode().hex()] = ids(chat(msg))
    vectors["think"] = ids(chat("hi", True))
    vectors["raw"] = ids(raw(MESSAGES[-1]))
    vectors["thinking"] = ids(chat(MESSAGES[-1], True))
    vectors["opening"] = 1 + len(raw("user\n"))
    vectors["known"] = 1 + len(raw("user\nIt's 2026: we're running Qwen3 on"))
    for name, prompt in [("hi", chat("hi")), ("numeric", [5, 17, 300, 42, 99])]:
        logits = Reference(model).prefill(prompt)
        exact = F32Reference(checkpoint).logits(prompt)
        cos = logits @ exact / (np.linalg.norm(logits) * np.linalg.norm(exact))
        same = logits.argmax() == exact.argmax()
        vectors[name] = f"f32 cosine: {cos:.6f}  same next token: {same}"

    oracle = directory / "oracle"
    tiny.make(oracle)
    hf = Tokenizer.from_file(str(oracle / "tokenizer.json"))
    assert Tokenizer.from_file(str(checkpoint / "tokenizer.json")).get_vocab() == hf.get_vocab()
    with (GOLDEN / "bpe.tsv").open("w") as out:
        for text in SAMPLES + fuzz(1500) + [tiny.CORPUS.decode()]:
            tokens = hf.encode(text, add_special_tokens=False).ids
            assert raw(text) == tokens and bpe.decode(v, tokens) == text.encode()
            out.write(f"{text.encode().hex()}\t{ids(tokens) or '-'}\n")
    (GOLDEN / "expected.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in vectors.items()))


def real_model(path):
    model = modelfile.read(path)
    prompt = [
        151644,
        872,
        198,
        9707,
        11,
        1246,
        525,
        498,
        3351,
        30,
        358,
        1079,
        264,
        1273,
        315,
        279,
        5785,
        1714,
        13,
        576,
        3974,
        13876,
        38835,
        34208,
        916,
        279,
        15678,
        5562,
        13,
        7414,
        13,
        151645,
        198,
        151644,
        77091,
        198,
    ]
    (GOLDEN / f"qwen-{model.config.dim}.tsv").write_text(
        f"{','.join(map(str, prompt))}\t{trace(model, prompt, 3)}\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", type=Path)
    parser.add_argument("--model", type=Path, action="append")
    args = parser.parse_args()
    if args.hf_dir:
        hf = Tokenizer.from_file(str(args.hf_dir / "tokenizer.json"))
        with (GOLDEN / "qwen-bpe.tsv").open("w") as out:
            for text in SAMPLES + fuzz(500):
                tokens = hf.encode(text, add_special_tokens=False).ids
                out.write(f"{text.encode().hex()}\t{ids(tokens) or '-'}\n")
    if args.model:
        for path in args.model:
            real_model(path)
    elif not args.hf_dir:
        with tempfile.TemporaryDirectory() as work:
            generate(Path(work))
