import re
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import ROOT, qemu_accel
from test_kernel import reference_tokens

TOOLS = ("grub-mkrescue", "xorriso", "mformat")
OVMF = [
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
]

pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in TOOLS), reason="needs grub-mkrescue, xorriso and mformat"
)


@pytest.fixture(scope="module")
def iso(kernel, tiny_model_path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("iso") / "token0.iso"
    subprocess.run(
        [ROOT / "scripts" / "iso.sh", tiny_model_path, "-o", out, "--", "tokens=1,2,3", "n=3"],
        check=True,
        capture_output=True,
    )
    return out


def boot_iso(iso: Path, firmware: list[str]) -> bytes:
    cmd = [
        "qemu-system-x86_64", *qemu_accel(), "-m", "512M", "-smp", "2",
        "-display", "none", "-serial", "stdio", "-monitor", "none", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=4", *firmware, "-cdrom", str(iso),
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    assert out.returncode == 1, out.stdout[-2000:]
    return out.stdout


def gens(stdout: bytes) -> list[tuple[int, int]]:
    return [(int(t), int(b, 16)) for t, b in re.findall(rb"gen (\d+) ([0-9a-f]{16})", stdout)]


def test_bios_boot(iso, tiny_model):
    assert gens(boot_iso(iso, [])) == reference_tokens(tiny_model, [1, 2, 3], 3)


def test_uefi_boot(iso, tiny_model, tmp_path):
    found = next(((c, v) for c, v in OVMF if Path(c).exists() and Path(v).exists()), None)
    if found is None:
        pytest.skip("no OVMF firmware")
    code, vars_template = found
    variables = tmp_path / "vars.fd"
    shutil.copy(vars_template, variables)
    firmware = [
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
    ]  # fmt: skip
    assert gens(boot_iso(iso, firmware)) == reference_tokens(tiny_model, [1, 2, 3], 3)


def test_iso_script_refuses_bad_arguments(tmp_path):
    script = ROOT / "scripts" / "iso.sh"
    missing = subprocess.run([script], capture_output=True, text=True, check=False)
    assert missing.returncode == 1 and "which model" in missing.stderr
    absent = subprocess.run([script, tmp_path / "x.t0"], capture_output=True, text=True)
    assert absent.returncode == 1 and "missing" in absent.stderr
