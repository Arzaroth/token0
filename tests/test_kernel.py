import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import KERNEL, boot, cli

from token0 import modelfile
from token0.reference import Reference

GEN = re.compile(rb"^gen (\d+) ([0-9a-f]{16})\r?$", re.M)


def kernel_tokens(model_path: Path, tokens: list[int], n: int, memory: str = "512M"):
    out = boot(
        f"tokens={','.join(map(str, tokens))} n={n}",
        initrd=model_path,
        memory=memory,
        timeout=300,
    )
    assert out.returncode == 1, out.stdout.decode(errors="replace")
    return [(int(t), int(bits, 16)) for t, bits in GEN.findall(out.stdout)]


def reference_tokens(model: modelfile.Model, tokens: list[int], n: int):
    ref = Reference(model)
    logits = ref.prefill(tokens)
    out = []
    for i in range(n):
        tok = int(np.argmax(logits))
        out.append((tok, int(logits[tok : tok + 1].view(np.uint32)[0])))
        if i < n - 1:
            logits = ref.step(tok)
    return out


@pytest.mark.parametrize(
    "prompt",
    [
        [1, 2, 3],
        [490, 7, 7, 7, 120, 33, 0, 491],
        [5, 300, 17, 17, 2, 481, 9, 60, 61, 62, 255, 1, 400, 33, 33, 128, 7, 8, 9, 10, 11],
    ],
)
def test_kernel_matches_the_reference_bit_for_bit(kernel, tiny_model, tiny_model_path, prompt):
    expected = reference_tokens(tiny_model, prompt, 12)
    ids = ",".join(map(str, prompt))
    trace = cli("reference", tiny_model_path, "--tokens", ids, "-n", "12", "--trace")
    assert [(int(t), int(bits, 16)) for t, bits in GEN.findall(trace.encode())] == expected
    assert kernel_tokens(tiny_model_path, prompt, 12) == expected


def test_model_summary_is_printed(kernel, tiny_model_path):
    out = boot("tokens=1 n=1", initrd=tiny_model_path)
    assert b"model: 2 layers, dim 256, vocab 495, context 128" in out.stdout
    assert b"cpus: 1, threads 1, " in out.stdout


def test_context_option_is_capped_by_the_file(kernel, tiny_model_path):
    out = boot("ctx=64 tokens=1 n=1", initrd=tiny_model_path)
    assert b"context 64," in out.stdout
    out = boot("ctx=100000 tokens=1 n=1", initrd=tiny_model_path)
    assert b"context 128," in out.stdout


def panic(append: str, initrd: Path | None) -> bytes:
    out = boot(append, initrd=initrd)
    assert out.returncode == 0x7E * 2 + 1, out.stdout
    return out.stdout


def test_missing_model_panics(kernel):
    assert b"panic: no model" in panic("tokens=1", None)


def test_foreign_module_panics(kernel, tmp_path):
    bogus = tmp_path / "bogus.t0"
    bogus.write_bytes(b"\0" * 8192)
    assert b"not a token0 model file" in panic("tokens=1", bogus)


@pytest.mark.parametrize(
    ("offset", "value", "message"),
    [(8, b"\x02", b"format version"), (16 + 4, b"\x60", b"multiples of 128")],
)
def test_bad_header_panics(kernel, tiny_model_path, tmp_path, offset, value, message):
    data = bytearray(tiny_model_path.read_bytes())
    data[offset : offset + len(value)] = value
    bad = tmp_path / "bad.t0"
    bad.write_bytes(bytes(data))
    assert message in panic("tokens=1", bad)


def test_truncated_model_panics(kernel, tiny_model_path, tmp_path):
    bad = tmp_path / "short.t0"
    bad.write_bytes(tiny_model_path.read_bytes()[:-4096])
    assert b"module size does not match" in panic("tokens=1", bad)


@pytest.mark.skipif(
    "TOKEN0_MODEL" not in os.environ, reason="set TOKEN0_MODEL to a converted Qwen3 .t0"
)
def test_qwen3_matches_the_reference():
    path = Path(os.environ["TOKEN0_MODEL"])
    model = modelfile.read(path)
    user = [9707, 11, 1246, 525, 498, 3351, 30, 358, 1079, 264, 1273, 315, 279, 5785, 1714, 13]
    user += [576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 7414, 13]
    prompt = [151644, 872, 198, *user, 151645, 198, 151644, 77091, 198]
    got = kernel_tokens(path, prompt, 3, memory="4G")
    assert got == reference_tokens(model, prompt, 3)
    ids = ",".join(map(str, prompt))
    trace = cli("reference", path, "--tokens", ids, "-n", "3", "--trace")
    assert [(int(t), int(bits, 16)) for t, bits in GEN.findall(trace.encode())] == got


def test_prompt_words_are_not_options(kernel, tiny_model_path):
    out = boot("n=2 prompt=should I exit with think and n=9 ctx=8?", initrd=tiny_model_path)
    assert out.returncode == 1
    text = out.stdout.replace(b"\r\n", b"\n")
    assert b"context 128," in text and b"[2 tokens" in text and b"context full" not in text


@pytest.mark.parametrize(
    ("append", "message"),
    [
        ("ctx=8 tokens=1,2,3,4,5 n=8", b"runs past the context"),
        ("tokens=1,99999 n=1", b"past the vocabulary"),
        ("tokens=1,,2", b"comma-separated"),
        ("tokens=", b"comma-separated"),
    ],
)
def test_tokens_are_checked(kernel, tiny_model_path, append, message):
    assert message in panic(append, tiny_model_path)


def corrupt(path: Path, tmp_path: Path, patches: dict[int, bytes]) -> Path:
    data = bytearray(path.read_bytes())
    for offset, value in patches.items():
        data[offset : offset + len(value)] = value
    bad = tmp_path / "bad.t0"
    bad.write_bytes(bytes(data))
    return bad


@pytest.mark.parametrize(
    "patches",
    [
        {28: b"\0\0\0\0"},  # no kv heads
        {28: b"\3\0\0\0"},  # heads not a multiple of kv heads
        {16: b"\0\0\0\0"},  # no layers
        {56: b"\x1f\0\0\0"},  # merge table bits out of range
        {64 + 5 * 8: b"\xff\xff\xff\x00"},  # embedding offset past the end
        {136: b"\0\0\0\0\0\0\0\0"},  # layer stride 0
        {176 + 4 * 8: b"\0\0\0\x01"},  # QKV offset past the layer
        {152: b"\xff\xff\x00\x00"},  # special id past the vocabulary
    ],
)
def test_out_of_range_headers_panic(kernel, tiny_model_path, tmp_path, patches):
    message = panic("tokens=1", corrupt(tiny_model_path, tmp_path, patches))
    assert b"model header out of range" in message


def test_corrupt_token_index_panics(kernel, tiny_model, tiny_model_path, tmp_path):
    head = tiny_model_path.read_bytes()[: modelfile.HEADER_SIZE]
    index_at = modelfile.OFFSETS.unpack_from(head, modelfile.OFFSETS_AT)[0]
    bad = corrupt(tiny_model_path, tmp_path, {index_at + 4: b"\xff\xff\xff\x7f"})
    assert b"model header out of range" in panic("tokens=1", bad)


def test_cpu_without_avx2_panics(kernel, tiny_model_path):
    out = subprocess.run(
        [
            "qemu-system-x86_64",
            "-cpu",
            "qemu64",
            "-m",
            "256M",
            "-display",
            "none",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-no-reboot",
            "-device",
            "isa-debug-exit,iobase=0xf4,iosize=4",
            "-kernel",
            str(KERNEL),
            "-initrd",
            str(tiny_model_path),
            "-append",
            "tokens=1",
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 0x7E * 2 + 1
    assert b"lacks AVX2" in out.stdout


def test_bench_reports_both_rates(kernel, tiny_model_path):
    out = boot("bench=16,8", initrd=tiny_model_path, smp=2)
    assert out.returncode == 1
    assert re.search(rb"bench: 16 prefill at \d+\.\d tok/s, 8 decode at \d+\.\d tok/s", out.stdout)


def test_bench_longer_than_the_context_panics(kernel, tiny_model_path):
    assert b"needs more context" in panic("ctx=32 bench=30,8", tiny_model_path)


def test_vnni_and_avx2_give_the_same_bits(kernel, tiny_model_path):
    runs = [
        boot(f"{opt} tokens=4,5,6,7,8,9,10,11,12,13,14 n=6", initrd=tiny_model_path)
        for opt in ("", "novnni")
    ]
    assert b", AVX2" in runs[1].stdout
    gens = [re.findall(rb"gen \d+ [0-9a-f]+", r.stdout) for r in runs]
    assert len(gens[0]) == 6 and gens[0] == gens[1]


def test_avx2_only_cpu_prefills_with_the_reference_bits(kernel, tiny_model, tiny_model_path):
    prompt = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    out = boot(
        f"tokens={','.join(map(str, prompt))} n=4",
        initrd=tiny_model_path,
        cpu_extra="-avx512f,-avx512vl,-avx512vnni",
    )
    assert b", AVX2" in out.stdout, out.stdout.decode(errors="replace")
    got = [(int(t), int(b, 16)) for t, b in GEN.findall(out.stdout)]
    assert got == reference_tokens(tiny_model, prompt, 4)
