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
    smp: int = 1,
    stdin: bytes = b"",
    timeout: float = 60,
) -> subprocess.CompletedProcess[bytes]:
    cmd = [
        "qemu-system-x86_64",
        *qemu_accel(),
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
    return subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout, check=False)


@pytest.fixture(scope="session")
def kernel() -> Path:
    if not KERNEL.exists():
        pytest.fail("build/token0.bin is missing: run `mise run build` first")
    return KERNEL
