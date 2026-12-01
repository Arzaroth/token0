import os
import random
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from token0 import bpe
from token0.tiny import CORPUS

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


def check_against(hf: Tokenizer, vocab: bpe.Vocab, table, texts: list[str]) -> None:
    for text in texts:
        ours = bpe.encode(vocab, table, text.encode())
        assert ours == hf.encode(text, add_special_tokens=False).ids, repr(text)
        assert bpe.decode(vocab, ours) == text.encode()


def test_tiny_tokenizer_matches_hugging_face(tiny_dir, tiny_model):
    hf = Tokenizer.from_file(str(tiny_dir / "tokenizer.json"))
    texts = SAMPLES + fuzz(1500) + [CORPUS.decode()]
    check_against(hf, tiny_model.vocab, tiny_model.merge_table, texts)


def test_pretokens_before_the_last_survive_more_typing(tiny_dir, tiny_model):
    hf = Tokenizer.from_file(str(tiny_dir / "tokenizer.json"))
    v, table = tiny_model.vocab, tiny_model.merge_table
    opening = bpe.encode(v, table, b"user\n")
    lines = [t.replace("\r", "").replace("\n", "") for t in SAMPLES + fuzz(400)]
    for line in lines:
        data = line.encode()
        whole = hf.encode("user\n" + line, add_special_tokens=False).ids
        for cut in range(len(data) + 1):
            ahead = [*opening]
            for piece in bpe.pretokenize(data[:cut])[:-1]:
                ahead += bpe.encode(v, table, piece)
            assert whole[: len(ahead)] == ahead, (line, cut)


@pytest.mark.skipif("TOKEN0_HF_DIR" not in os.environ, reason="set TOKEN0_HF_DIR to a Qwen3 dir")
def test_qwen3_tokenizer_matches_hugging_face():
    import json

    directory = Path(os.environ["TOKEN0_HF_DIR"])
    vocab = bpe.Vocab.from_tokenizer_json(
        json.loads((directory / "tokenizer.json").read_text()), 151936
    )
    hf = Tokenizer.from_file(str(directory / "tokenizer.json"))
    check_against(hf, vocab, vocab.merge_table(), SAMPLES + fuzz(500))


def test_chat_prompt_layout(tiny_model):
    v, table = tiny_model.vocab, tiny_model.merge_table
    sp = v.specials
    ids = bpe.chat_prompt(v, table, b"hi", think=False)
    text = b"".join(v.token_bytes[i] for i in ids)
    assert text == (
        b"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert ids[0] == sp["<|im_start|>"]
    thinking = bpe.chat_prompt(v, table, b"hi", think=True)
    assert b"".join(v.token_bytes[i] for i in thinking).endswith(b"assistant\n")


def test_lookup_misses_unknown_pairs(tiny_model):
    assert bpe.lookup(tiny_model.merge_table, 0xFFFF, 0xFFFF) is None


def test_non_bpe_tokenizer_is_refused():
    with pytest.raises(ValueError, match="unsupported tokenizer"):
        bpe.Vocab.from_tokenizer_json({"model": {"type": "WordPiece"}}, 10)


def test_missing_special_tokens_are_refused(tiny_dir):
    import json

    tok = json.loads((tiny_dir / "tokenizer.json").read_text())
    tok["added_tokens"] = tok["added_tokens"][:2]
    with pytest.raises(ValueError, match="lacks special tokens"):
        bpe.Vocab.from_tokenizer_json(tok, 600)


def test_merges_as_strings_are_accepted(tiny_dir):
    import json

    tok = json.loads((tiny_dir / "tokenizer.json").read_text())
    as_lists = bpe.Vocab.from_tokenizer_json(tok, 600).merges
    tok["model"]["merges"] = [" ".join(m) for m in tok["model"]["merges"]]
    assert bpe.Vocab.from_tokenizer_json(tok, 600).merges == as_lists
