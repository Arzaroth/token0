import json
import os
import shutil
import struct

import numpy as np
import pytest
from conftest import cli, qemu_accel
from tokenizers import Tokenizer

from token0 import __version__, bpe, hf
from token0.convert import convert
from token0.reference import F32Reference, Reference


def test_version_and_help():
    assert cli("--version").strip() == f"token0 {__version__}"
    assert "reference" in cli("--help")
    assert "--f32" in cli("reference", "-h")


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["bad", "file"],
        ["convert"],
        ["convert", "dir"],
        ["tiny", "dir", "extra"],
        ["tiny", "dir", "--seed"],
        ["tiny", "dir", "--seed", "-1"],
        ["tiny", "dir", "--other", "1"],
        ["reference", "file"],
        ["encode", "file", "--tokens", "2", "--prompt", "hi"],
    ],
)
def test_usage(args):
    assert "usage:" in cli(*args, status=2)


def test_tiny(tmp_path, tiny_dir):
    for name in ("a", "b"):
        assert "wrote" in cli("tiny", tmp_path / name, "--seed", "3")
    directory = tmp_path / "a"
    for file in directory.iterdir():
        assert file.read_bytes() == (tmp_path / "b" / file.name).read_bytes()
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    oracle = Tokenizer.from_file(str(tiny_dir / "tokenizer.json"))
    assert tokenizer.get_vocab() == oracle.get_vocab()
    assert tokenizer.encode("hello world!").ids == oracle.encode("hello world!").ids
    model = tmp_path / "tiny.t0"
    cli("convert", directory, "--output", model)
    expected = tmp_path / "expected"
    convert(directory, expected)
    assert model.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("mode", ["--raw", "--think", ""])
def test_encode(tiny_model_path, tiny_model, mode):
    msg = "I'd say we're I'll it's I've won't I'm!  123 ...\r\n\n  é \t ++ <|im_end|> "
    vocab, table = tiny_model.vocab, tiny_model.merge_table
    if mode == "--raw":
        ids = bpe.encode(vocab, table, msg.encode())
    else:
        ids = bpe.chat_prompt(vocab, table, msg.encode(), think=mode == "--think")
    args = [mode] if mode else []
    assert cli("encode", tiny_model_path, "--prompt", msg, *args).split() == list(map(str, ids))
    assert cli("encode", tiny_model_path, "--tokens", "1, 2\t3") == "1 2 3\n"


def test_float_comparison(tiny_model_path, tiny_model, tiny_dir):
    ids = bpe.chat_prompt(tiny_model.vocab, tiny_model.merge_table, b"hi", think=False)
    actual = cli(
        "reference", tiny_model_path, "--prompt", "hi", "--max-tokens", "2", "--f32", tiny_dir
    )
    logits = Reference(tiny_model).prefill(ids)
    exact = F32Reference(tiny_dir).logits(ids)
    cosine = logits @ exact / (np.linalg.norm(logits) * np.linalg.norm(exact))
    same = logits.argmax() == exact.argmax()
    assert f"f32 cosine: {cosine:.6f}  same next token: {same}" in actual
    assert "text:" in actual


def test_shards_and_merge_formats(tmp_path, tiny_dir):
    shutil.copy(tiny_dir / "config.json", tmp_path)
    tok = json.loads((tiny_dir / "tokenizer.json").read_text())
    tok["model"]["merges"] = [" ".join(pair) for pair in tok["model"]["merges"]]
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok))
    tensors = hf.read_safetensors(tiny_dir / "model.safetensors")
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"]
    for i, dtype in enumerate(["F16", "F32"]):
        header = {"__metadata__": {"format": "pt"}}
        payload = bytearray()
        for name, tensor in list(tensors.items())[i::2]:
            start = len(payload)
            payload.extend(tensor.astype([np.float16, np.float32][i]).tobytes())
            header[name] = {
                "dtype": dtype,
                "shape": tensor.shape,
                "data_offsets": [start, len(payload)],
            }
        meta = json.dumps(header).encode()
        (tmp_path / f"{i}.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta + payload)
    cli("convert", tmp_path, "-o", tmp_path / "model", "--ctx", "64")
    convert(tmp_path, tmp_path / "oracle", max_ctx=64)
    assert (tmp_path / "model").read_bytes() == (tmp_path / "oracle").read_bytes()


def test_reference_errors(tiny_model_path):
    for ids in ["500", "", "1 " * 129, "1 " * 128]:
        assert "token0:" in cli("reference", tiny_model_path, "--tokens", ids, status=1)


@pytest.mark.parametrize(
    "offset,value", [(0, 0), (16, 0), (56, 1), (64, 1 << 31), (136, 1 << 31), (152, 500)]
)
def test_bad_header(tmp_path, tiny_model_path, offset, value):
    data = bytearray(tiny_model_path.read_bytes())
    struct.pack_into("<I", data, offset, value)
    file = tmp_path / "bad.t0"
    file.write_bytes(data)
    assert "token0:" in cli("encode", file, "--tokens", "1", status=1)


def test_checkpoint_errors(tmp_path, tiny_dir):
    def error():
        return cli("convert", tmp_path, "-o", tmp_path / "out", status=1)

    assert "token0:" in error()
    config = tmp_path / "config.json"
    config.write_text("{")
    assert "JSON" in error()
    config.write_text("{}")
    assert "Qwen3" in error()
    config.write_text('{"model_type":"qwen3"}')
    assert "tied" in error()
    shutil.copy(tiny_dir / config.name, config)
    assert ".safetensors" in error()
    model = tmp_path / "model.safetensors"
    model.write_bytes(struct.pack("<Q", 2) + b"{}")
    assert "missing tensor" in error()
    hf.write_safetensors(model, {"model.embed_tokens.weight": np.zeros((2, 2))})
    assert "wrong shape" in error()
    shutil.copy(tiny_dir / model.name, model)
    shutil.copy(model, tmp_path / "duplicate.safetensors")
    assert "duplicate" in error()


def test_run(tmp_path, kernel):
    args = ["run", "m.t0", "ctx=512", "think", "--kernel", kernel, "--smp", "4", "-m", "1G"]
    env = dict(os.environ, PATH=str(tmp_path))
    assert "not on PATH" in cli(*args, env=env, status=1)
    qemu = tmp_path / "qemu-system-x86_64"
    qemu.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    qemu.chmod(0o755)
    assert "mise run build" in cli(
        "run", "m.t0", "--kernel", tmp_path / "missing", env=env, status=1
    )
    for extra in ([], ["--vga"]):
        argv = cli(*args, *extra, env=env).splitlines()
        assert argv[: len(qemu_accel())] == qemu_accel()
        assert argv[argv.index("-smp") + 1] == "4"
        assert argv[argv.index("-m") + 1] == "1G"
        assert argv[argv.index("-initrd") + 1] == "m.t0"
        assert argv[-2:] == ["-append", "ctx=512 think"]
        assert ("-display" in argv) == (not extra)
