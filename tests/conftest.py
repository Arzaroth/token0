import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KERNEL = ROOT / "build" / "token0.bin"


def qemu_accel() -> list[str]:
    if os.access("/dev/kvm", os.R_OK | os.W_OK):
        return ["-enable-kvm", "-cpu", "host"]
    return ["-cpu", "max"]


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
    return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, check=False)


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
    convert(tiny_dir, path, max_ctx=128)
    return path


@pytest.fixture(scope="session")
def tiny_model(tiny_model_path):
    from token0 import modelfile

    return modelfile.read(tiny_model_path)
