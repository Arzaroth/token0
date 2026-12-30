import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KERNEL = ROOT / "build" / "token0.bin"


def cli(*args, status=0, **kwargs):
    prefix = []
    if coverage := os.environ.get("TOKEN0_COVERAGE_DIR"):
        prefix = [
            shutil.which("kcov") or "kcov",
            "--collect-only",
            f"--include-path={ROOT}/host/",
            tempfile.mkdtemp(prefix="run-", dir=coverage),
        ]
    proc = subprocess.run(
        [*prefix, ROOT / ("build/measured" if coverage else "build/token0"), *args],
        capture_output=True,
        timeout=60,
        **kwargs,
    )
    assert proc.returncode == status, (args, proc.stdout, proc.stderr)
    return (proc.stderr if status else proc.stdout).decode()


def qemu_accel() -> list[str]:
    if os.access("/dev/kvm", os.R_OK | os.W_OK):
        return ["-enable-kvm", "-cpu", "host"]
    return ["-cpu", "max"]


def qemu_cmd(
    append: str,
    *,
    initrd: Path | None = None,
    memory: str = "512M",
    smp: int | str = 1,
    cpu_extra: str = "",
    machine: str = "",
) -> list[str]:
    accel = qemu_accel()
    if cpu_extra:
        accel[-1] += "," + cpu_extra
    cmd = [
        "qemu-system-x86_64",
        *accel,
        "-m", memory,
        "-smp", str(smp),
        "-display", "none",
        "-serial", "stdio",
        "-monitor", "none",
        "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
        "-kernel", str(KERNEL),
        "-append", append,
    ]  # fmt: skip
    if initrd is not None:
        cmd += ["-initrd", str(initrd)]
    if machine:
        cmd += ["-machine", machine]
    return cmd


def boot(
    append: str,
    *,
    initrd: Path | None = None,
    memory: str = "512M",
    smp: int | str = 1,
    stdin: bytes = b"",
    timeout: float = 60,
    cpu_extra: str = "",
    machine: str = "",
) -> subprocess.CompletedProcess[bytes]:
    cmd = qemu_cmd(
        append, initrd=initrd, memory=memory, smp=smp, cpu_extra=cpu_extra, machine=machine
    )
    return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, check=False)


def boot_typed(
    append: str,
    pieces: list[bytes],
    *,
    initrd: Path | None = None,
    memory: str = "512M",
    smp: int | str = 1,
    pause: float = 0.3,
    timeout: float = 60,
) -> subprocess.CompletedProcess[bytes]:
    """Boots, waits for the first prompt, then writes each piece after a pause."""
    cmd = qemu_cmd(append, initrd=initrd, memory=memory, smp=smp)
    out = bytearray()
    prompted = threading.Event()
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as proc:

        def read() -> None:
            while chunk := os.read(proc.stdout.fileno(), 4096):
                out.extend(chunk)
                if b"\n> " in out:
                    prompted.set()
            prompted.set()

        reader = threading.Thread(target=read)
        reader.start()
        try:
            prompted.wait(timeout)
            if b"\n> " in out:
                for piece in pieces:
                    time.sleep(pause)
                    proc.stdin.write(piece)
                    proc.stdin.flush()
            proc.stdin.close()
            proc.wait(timeout)
        except BrokenPipeError:
            proc.wait(timeout)
        finally:
            proc.kill()
            reader.join()
    return subprocess.CompletedProcess(cmd, proc.returncode, bytes(out), b"")


@pytest.fixture(scope="session")
def kernel() -> Path:
    if not KERNEL.exists():
        pytest.fail("build/token0.bin is missing: run `mise run build` first")
    return KERNEL


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> Path:
    from token0 import tiny

    directory = tmp_path_factory.mktemp("tiny")
    tiny.make(directory)
    return directory


@pytest.fixture(scope="session")
def tiny_model_path(tiny_dir, tmp_path_factory) -> Path:
    from token0.convert import convert

    path = tmp_path_factory.mktemp("t0") / "tiny.t0"
    expected = path.with_suffix(".expected")
    convert(tiny_dir, expected, max_ctx=128)
    cli("convert", tiny_dir, "-o", path, "--ctx", "128")
    assert path.read_bytes() == expected.read_bytes()
    return path


@pytest.fixture(scope="session")
def tiny_model(tiny_model_path):
    from token0 import modelfile

    return modelfile.read(tiny_model_path)
