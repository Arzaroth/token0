"""The `token0` command: build model files and run the reference."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from token0 import __version__, bpe, modelfile, tiny
from token0.convert import convert
from token0.reference import F32Reference, Reference


def _ids(text: str) -> list[int]:
    return [int(t) for t in text.replace(",", " ").split()]


def _prompt(model: modelfile.Model, args: argparse.Namespace) -> list[int]:
    if args.tokens is not None:
        return _ids(args.tokens)
    text = args.prompt.encode()
    if args.raw:
        return bpe.encode(model.vocab, model.merge_table, text)
    return bpe.chat_prompt(model.vocab, model.merge_table, text, think=args.think)


def cmd_convert(args: argparse.Namespace) -> int:
    convert(args.checkpoint, args.output, args.ctx)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


def cmd_tiny(args: argparse.Namespace) -> int:
    tiny.make(args.directory, seed=args.seed)
    print(f"wrote a tiny checkpoint to {args.directory}")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    model = modelfile.read(args.model)
    print(" ".join(map(str, _prompt(model, args))))
    return 0


def cmd_reference(args: argparse.Namespace) -> int:
    model = modelfile.read(args.model)
    prompt = _prompt(model, args)
    sp = model.vocab.specials
    stop = () if args.tokens is not None else (sp["<|im_end|>"], sp["<|endoftext|>"])
    ref = Reference(model)
    out = list(ref.generate(prompt, args.max_tokens, stop))
    print("prompt:", " ".join(map(str, prompt)))
    print("tokens:", " ".join(map(str, out)))
    text = bpe.decode(model.vocab, [t for t in out if t not in stop])
    print("text:", text.decode(errors="replace"))
    if args.f32 is not None:
        logits = Reference(model).prefill(prompt)
        exact = F32Reference(args.f32).logits(prompt)
        cos = float(logits @ exact / (np.linalg.norm(logits) * np.linalg.norm(exact)))
        same = int(np.argmax(logits)) == int(np.argmax(exact))
        print(f"f32 cosine: {cos:.6f}  same next token: {same}")
    return 0


def qemu_command(args: argparse.Namespace) -> list[str]:
    qemu = shutil.which("qemu-system-x86_64")
    if qemu is None:
        raise OSError("qemu-system-x86_64 is not on PATH")
    if not args.kernel.exists():
        raise OSError(f"{args.kernel} is missing: run `mise run build`")
    if os.access("/dev/kvm", os.R_OK | os.W_OK):
        accel = ["-enable-kvm", "-cpu", "host"]
    else:
        accel = ["-cpu", "max"]
    cmd = [qemu, *accel, "-m", args.memory, "-smp", str(args.smp), "-no-reboot"]
    cmd += ["-device", "isa-debug-exit,iobase=0xf4,iosize=4"]
    if args.vga:
        cmd += ["-serial", "mon:stdio"]
    else:
        cmd += ["-display", "none", "-serial", "mon:stdio"]
    cmd += ["-kernel", str(args.kernel), "-initrd", str(args.model)]
    cmd += ["-append", " ".join(args.options)]
    return cmd


def cmd_run(args: argparse.Namespace) -> int:
    cmd = qemu_command(args)
    os.execv(cmd[0], cmd)
    return 0  # pragma: no cover


def _add_prompt(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", type=Path, help=".t0 model file")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="user message, wrapped in the chat template")
    src.add_argument("--tokens", help="token ids, fed as they are")
    p.add_argument("--raw", action="store_true", help="encode --prompt without the template")
    p.add_argument("--think", action="store_true", help="leave thinking on")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="token0", description=__doc__)
    p.add_argument("--version", action="version", version=f"token0 {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="Hugging Face Qwen3 checkpoint to a .t0 file")
    c.add_argument("checkpoint", type=Path, help="directory with config.json, tokenizer.json")
    c.add_argument("-o", "--output", type=Path, required=True)
    c.add_argument("--ctx", type=int, default=modelfile.DEFAULT_CTX, help="RoPE table length")
    c.set_defaults(func=cmd_convert)

    t = sub.add_parser("tiny", help="write a tiny random Qwen3 checkpoint")
    t.add_argument("directory", type=Path)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=cmd_tiny)

    e = sub.add_parser("encode", help="print the token ids of a prompt")
    _add_prompt(e)
    e.set_defaults(func=cmd_encode)

    r = sub.add_parser("reference", help="greedy generation with the numpy reference")
    _add_prompt(r)
    r.add_argument("-n", "--max-tokens", type=int, default=32)
    r.add_argument("--f32", type=Path, metavar="CHECKPOINT", help="compare with float64 logits")
    r.set_defaults(func=cmd_reference)

    q = sub.add_parser("run", help="boot the kernel with a model under QEMU")
    q.add_argument("model", type=Path, help=".t0 model file")
    q.add_argument("options", nargs="*", help="kernel command line words (ctx=, n=, think...)")
    q.add_argument("--kernel", type=Path, default=Path("build/token0.bin"))
    q.add_argument("-m", "--memory", default="2G")
    q.add_argument("--smp", type=int, default=os.cpu_count() or 1)
    q.add_argument("--vga", action="store_true", help="open the VGA window too")
    q.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as err:
        print(f"token0: {err}", file=sys.stderr)
        return 1
