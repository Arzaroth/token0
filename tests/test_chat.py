import re
import subprocess
import time

import numpy as np
import pytest
from conftest import KERNEL, boot, boot_typed, qemu_accel

from token0 import bpe
from token0.reference import Reference

PROMPT_IDS = re.compile(rb"prompt ids: ([0-9 ]+)")
AHEAD_IDS = re.compile(rb"ahead ids: ([0-9 ]+)")


def run_chat(model_path, lines: list[str], append: str = "", memory: str = "512M"):
    stdin = "".join(line + "\n" for line in [*lines, "/halt"]).encode()
    out = boot(append, initrd=model_path, stdin=stdin, memory=memory, timeout=120)
    assert out.returncode == 1, out.stdout.decode(errors="replace")
    return out.stdout.replace(b"\r\n", b"\n")


def reference_chat(model, messages: list[str], n: int, think: bool = False) -> list[bytes]:
    v, table, sp = model.vocab, model.merge_table, model.vocab.specials
    ref = Reference(model)
    replies = []
    for message in messages:
        logits = ref.prefill(bpe.chat_prompt(v, table, message.encode(), think=think))
        out: list[int] = []
        while True:
            tok = int(np.argmax(logits))
            if tok in (sp["<|im_end|>"], sp["<|endoftext|>"]):
                break
            out.append(tok)
            logits = ref.step(tok)
            if len(out) >= n:
                break
        ref.prefill([sp["<|im_end|>"], *bpe.encode(v, table, b"\n")])
        replies.append(bpe.decode(v, out))
    return replies


def replies(stdout: bytes, messages: list[str]) -> list[bytes]:
    out = []
    for message in messages:
        start = stdout.index(b"> " + message.encode() + b"\n") + len(message) + 3
        end = stdout.index(b"\n[", start)
        out.append(stdout[start:end])
        stdout = stdout[end:]
    return out


def test_two_turns_match_the_reference(kernel, tiny_model, tiny_model_path):
    messages = ["Hello there, what's 2+2?", "and the capital of France?"]
    out = run_chat(tiny_model_path, messages, "n=10")
    assert replies(out, messages) == reference_chat(tiny_model, messages, 10)
    assert out.count(b"> ") == 3
    assert out.endswith(b"bye\n")


def test_prompt_ids_match_the_host_tokenizer(kernel, tiny_model, tiny_model_path):
    texts = [
        "It's 2026: we're running Qwen3 on bare metal!",
        "  spaces\tand  tabs   and 'quotes' I'LL",
        "numbers 1234567890 café x**2 ((a)) [b] {c} <d/> ~!@#$%^&*",
    ]
    out = run_chat(tiny_model_path, texts, "n=1 print_tokens")
    got = [list(map(int, m.split())) for m in PROMPT_IDS.findall(out)]
    v, table = tiny_model.vocab, tiny_model.merge_table
    assert got == [bpe.chat_prompt(v, table, t.encode(), think=False) for t in texts]


def test_thinking_switches_the_template(kernel, tiny_model, tiny_model_path):
    out = run_chat(tiny_model_path, ["/think", "hi", "/nothink", "hi"], "n=1 print_tokens")
    assert b"thinking on" in out and b"thinking off" in out
    got = [list(map(int, m.split())) for m in PROMPT_IDS.findall(out)]
    v, table = tiny_model.vocab, tiny_model.merge_table
    assert got[0] == bpe.chat_prompt(v, table, b"hi", think=True)
    assert got[1] == bpe.chat_prompt(v, table, b"hi", think=False)


def test_think_flag_turns_thinking_on_from_the_start(kernel, tiny_model, tiny_model_path):
    out = run_chat(tiny_model_path, ["hi"], "think n=1 print_tokens")
    got = list(map(int, PROMPT_IDS.findall(out)[0].split()))
    assert got == bpe.chat_prompt(tiny_model.vocab, tiny_model.merge_table, b"hi", think=True)


def test_clear_resets_the_context(kernel, tiny_model_path):
    out = run_chat(tiny_model_path, ["hi", "/clear", "hi"], "n=4")
    first, second = re.findall(rb"\[4 tokens, .*?context (\d+)/", out)
    assert first == second
    assert b"context cleared" in out


def test_full_context_is_refused(kernel, tiny_model_path):
    out = run_chat(tiny_model_path, ["x " * 70], "ctx=64 n=4")
    assert b"context full" in out


def test_generation_stops_before_the_context_runs_out(kernel, tiny_model_path):
    out = run_chat(tiny_model_path, ["hi"], "ctx=40 n=1000")
    used, total = map(int, re.search(rb"context (\d+)/(\d+)\]", out).groups())
    assert used <= total == 40


def test_line_editing(kernel, tiny_model, tiny_model_path):
    out = run_chat(tiny_model_path, ["hellx\x7fo\x01", "café\x08\x08!"], "n=1 print_tokens")
    got = [list(map(int, m.split())) for m in PROMPT_IDS.findall(out)]
    v, table = tiny_model.vocab, tiny_model.merge_table
    assert got == [bpe.chat_prompt(v, table, t, think=False) for t in (b"hello", b"ca!")]


def test_unknown_command_prints_help(kernel, tiny_model_path):
    assert b"/halt     power off" in run_chat(tiny_model_path, ["/what"])


def test_crlf_and_empty_lines(kernel, tiny_model_path):
    stdin = b"\r\n\r\nhi\r\n/halt\r\n"
    out = boot("n=2", initrd=tiny_model_path, stdin=stdin, timeout=60)
    assert out.returncode == 1
    assert out.stdout.count(b"[2 tokens") == 1


def test_single_prompt_from_the_command_line(kernel, tiny_model, tiny_model_path):
    out = boot("n=5 prompt=What is the capital of France?", initrd=tiny_model_path)
    assert out.returncode == 1
    text = out.stdout.replace(b"\r\n", b"\n")
    (reply,) = reference_chat(tiny_model, ["What is the capital of France?"], 5)
    assert b"\n" + reply + b"\n[" in text


@pytest.mark.parametrize("n", [0])
def test_n_zero_means_until_the_context_fills(kernel, tiny_model_path, n):
    out = run_chat(tiny_model_path, ["hi"], f"ctx=48 n={n}")
    assert b"context 48/48]" in out


def test_timings_are_reported(kernel, tiny_model_path):
    out = run_chat(tiny_model_path, ["hi"], "n=3")
    assert re.search(rb"ready: \d+ ms after power-on, \d+ ms in the kernel", out)
    assert re.search(
        rb"\[3 tokens, \d+\.\d tok/s prefill, (\d+ typed ahead, )?\d+\.\d tok/s decode, context",
        out,
    )


def test_keyboard_works_without_a_serial_port(kernel, tiny_model_path):
    cmd = [
        "qemu-system-x86_64", *qemu_accel(), "-m", "512M",
        "-display", "none", "-serial", "none", "-monitor", "stdio", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
        "-kernel", str(KERNEL), "-initrd", str(tiny_model_path), "-append", "n=1",
    ]  # fmt: skip
    keys = b"".join(b"sendkey %s\n" % k for k in [b"ret", b"slash", b"h", b"a", b"l", b"t", b"ret"])
    qemu = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, bufsize=0)
    assert qemu.stdin is not None
    deadline = time.monotonic() + 60
    try:
        while qemu.poll() is None and time.monotonic() < deadline:
            time.sleep(0.5)
            qemu.stdin.write(keys)
    except BrokenPipeError:
        pass
    finally:
        if qemu.poll() is None:
            qemu.kill()
        qemu.wait()
        qemu.stdin.close()
    assert qemu.returncode == 1


def typed_chat(model_path, pieces: list[bytes], append: str = "", smp: int = 1) -> bytes:
    out = boot_typed(append, [*pieces, b"/halt\n"], initrd=model_path, smp=smp)
    assert out.returncode == 1, out.stdout.decode(errors="replace")
    return out.stdout.replace(b"\r\n", b"\n")


def test_opening_tokens_are_fed_while_waiting(kernel, tiny_model, tiny_model_path):
    messages = ["hi", "hello"]
    out = typed_chat(tiny_model_path, [b"hi\n", b"/nothink\n", b"hello\n"], "n=10")
    assert replies(out, messages) == reference_chat(tiny_model, messages, 10)
    opening = 1 + len(bpe.encode(tiny_model.vocab, tiny_model.merge_table, b"user\n"))
    assert out.count(b", %d typed ahead, " % opening) == 2


def test_clear_feeds_the_opening_tokens_again(kernel, tiny_model, tiny_model_path):
    out = typed_chat(tiny_model_path, [b"hi\n", b"/clear\n", b"hi\n"], "n=4")
    first, second = replies(out, ["hi", "hi"])
    assert first == second == reference_chat(tiny_model, ["hi"], 4)[0]


def test_full_context_after_typing_ahead_leaves_the_cache_as_it_was(
    kernel, tiny_model, tiny_model_path
):
    out = typed_chat(tiny_model_path, [b"x " * 70 + b"\n", b"hi\n"], "ctx=64 n=4")
    assert b"context full" in out
    (reply,) = replies(out, ["hi"])
    assert reply == reference_chat(tiny_model, ["hi"], 4)[0]


def ids(pattern: re.Pattern[bytes], out: bytes) -> list[list[int]]:
    return [list(map(int, m.split())) for m in pattern.findall(out)]


def check_typed_ahead(model, out: bytes, lines: list[str], n: int) -> list[list[int]]:
    v, table = model.vocab, model.merge_table
    prompts, ahead = ids(PROMPT_IDS, out), ids(AHEAD_IDS, out)
    assert prompts == [bpe.chat_prompt(v, table, t.encode(), think=False) for t in lines]
    assert len(ahead) == len(lines)
    for prompt, fed in zip(prompts, ahead, strict=True):
        assert prompt[: len(fed)] == fed
    got = re.findall(rb"ahead ids: [0-9 ]*\n(.*?)\n\[", out, re.DOTALL)
    assert got == reference_chat(model, lines, n)
    return ahead


@pytest.mark.parametrize("smp", [1, 4])
def test_finished_words_are_fed_while_typing(kernel, tiny_model, tiny_model_path, smp):
    pieces = [b"It's 2026: ", b"we're running ", b"Qwen3 on bare", b" metal!\n"]
    lines = ["It's 2026: we're running Qwen3 on bare metal!"]
    out = typed_chat(tiny_model_path, pieces, "n=10 print_tokens", smp=smp)
    (fed,) = check_typed_ahead(tiny_model, out, lines, 10)
    v, table = tiny_model.vocab, tiny_model.merge_table
    known = b"user\nIt's 2026: we're running Qwen3 on"
    assert len(fed) >= 1 + len(bpe.encode(v, table, known))
    assert b", %d typed ahead, " % len(fed) in out


def test_backspace_past_a_fed_word_rolls_back(kernel, tiny_model, tiny_model_path):
    pieces = [
        b"Write a haiku ",
        b"\x7f" * 6,
        b"poem about the sea",
        b"\x7f" * 3 + b"lake\n",
        b"hello world ",
        b"\x7f" * 12 + b"hey there friend\n",
    ]
    lines = ["Write a poem about the lake", "hey there friend"]
    out = typed_chat(tiny_model_path, pieces, "n=10 print_tokens")
    check_typed_ahead(tiny_model, out, lines, 10)


def test_a_line_that_becomes_a_command_feeds_nothing(kernel, tiny_model, tiny_model_path):
    pieces = [b"hello big world ", b"\x7f" * 16 + b"/think", b"\n", b"/nothink\n", b"hi\n"]
    out = typed_chat(tiny_model_path, pieces, "n=10 print_tokens")
    assert b"thinking on" in out and b"thinking off" in out
    (fed,) = check_typed_ahead(tiny_model, out, ["hi"], 10)
    assert len(fed) == 1 + len(bpe.encode(tiny_model.vocab, tiny_model.merge_table, b"user\n"))
