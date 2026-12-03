import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest
from conftest import KERNEL, ROOT, qemu_accel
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


@pytest.fixture(scope="module")
def chat_iso(kernel, tiny_model_path, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("iso") / "chat.iso"
    subprocess.run(
        [ROOT / "scripts" / "iso.sh", tiny_model_path, "-o", out], check=True, capture_output=True
    )
    return out


def ovmf(tmp_path: Path) -> list[str]:
    found = next(((c, v) for c, v in OVMF if Path(c).exists() and Path(v).exists()), None)
    if found is None:
        pytest.skip("no OVMF firmware")
    code, vars_template = found
    variables = tmp_path / "vars.fd"
    shutil.copy(vars_template, variables)
    return [
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
    ]  # fmt: skip


def font() -> dict[bytes, str]:
    glyphs = re.findall(
        r"^; 0x([0-9A-F]{2})[^\n]*\n((?:    db 0b[01]{8}\n){16})",
        (ROOT / "kernel" / "font.asm").read_text(),
        re.M,
    )
    assert len(glyphs) == 0x7F - 0x20
    return {
        bytes(int(b, 2) for b in re.findall(r"0b([01]{8})", rows)): chr(int(code, 16))
        for code, rows in glyphs
    }


def read_row(ppm: bytes, row: int, scale: int) -> str:
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", ppm)
    assert header, ppm[:20]
    width, pixels = int(header[1]), ppm[header.end() :]
    glyphs = font()
    text = ""
    for col in range(width // (8 * scale)):
        bitmap = bytearray(16)
        for y in range(16):
            for x in range(8):
                at = 3 * ((row * 16 + y) * scale * width + (col * 8 + x) * scale)
                if max(pixels[at : at + 3]) > 0x40:
                    bitmap[y] |= 0x80 >> x
        text += glyphs.get(bytes(bitmap), "?")
    return text.rstrip()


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


def screendump_and_quit(qemu: subprocess.Popen, monitor: Path, shot: Path) -> None:
    with socket.socket(socket.AF_UNIX) as mon:
        mon.settimeout(60)
        mon.connect(str(monitor))
        mon.sendall(f"screendump {shot}\n".encode())
        replies = b""
        while replies.count(b"(qemu)") < 2:
            reply = mon.recv(4096)
            assert reply, replies
            replies += reply
        mon.sendall(b"quit\n")
        qemu.wait(timeout=30)


def test_kernel_is_multiboot_and_multiboot2(kernel):
    for protocol in ("--is-x86-multiboot", "--is-x86-multiboot2"):
        assert subprocess.run(["grub-file", protocol, KERNEL], check=False).returncode == 0


def test_bios_boot(iso, tiny_model):
    stdout = boot_iso(iso, [])
    assert gens(stdout) == reference_tokens(tiny_model, [1, 2, 3], 3)
    assert b"cpus: 2," in stdout
    assert b"screen: " not in stdout


def test_uefi_boot(iso, tiny_model, tmp_path):
    stdout = boot_iso(iso, ovmf(tmp_path))
    assert gens(stdout) == reference_tokens(tiny_model, [1, 2, 3], 3)
    assert b"cpus: 2," in stdout
    assert re.search(rb"screen: \d+x\d+ framebuffer", stdout)


def test_uefi_framebuffer_shows_the_console(chat_iso, tmp_path):
    serial, monitor, shot = (
        tmp_path / "serial.log",
        tmp_path / "monitor.sock",
        tmp_path / "screen.ppm",
    )
    cmd = [
        "qemu-system-x86_64", *qemu_accel(), "-m", "512M", "-display", "none",
        "-serial", f"file:{serial}", "-monitor", f"unix:{monitor},server,nowait", "-no-reboot",
        *ovmf(tmp_path), "-cdrom", str(chat_iso),
    ]  # fmt: skip
    qemu = subprocess.Popen(cmd)
    try:
        deadline = time.monotonic() + 120
        while not (serial.exists() and b"\n> " in serial.read_bytes()):
            assert time.monotonic() < deadline and qemu.poll() is None, serial.read_bytes()[-2000:]
            time.sleep(0.2)
        screendump_and_quit(qemu, monitor, shot)
    finally:
        qemu.kill()
    width, height = map(int, re.search(rb"screen: (\d+)x(\d+)", serial.read_bytes()).groups())
    scale = max(1, min(width // 1280, height // 720))
    ppm = shot.read_bytes()
    assert read_row(ppm, 0, scale).startswith("token0 ")
    assert read_row(ppm, 1, scale) == f"screen: {width}x{height} framebuffer"


def wrapped(serial: bytes, cols: int) -> list[str]:
    lines, line = [], ""
    for ch in serial.replace(b"\r", b"").decode():
        if ch == "\n":
            lines.append(line)
            line = ""
            continue
        line += ch
        if len(line) == cols:
            lines.append(line)
            line = ""
    return [*lines, line]


def test_uefi_framebuffer_scrolls(chat_iso, tmp_path):
    console, monitor, shot = (
        tmp_path / "serial.sock",
        tmp_path / "monitor.sock",
        tmp_path / "screen.ppm",
    )
    cmd = [
        "qemu-system-x86_64", *qemu_accel(), "-m", "512M", "-display", "none",
        "-serial", f"unix:{console},server=on,wait=on",
        "-monitor", f"unix:{monitor},server,nowait", "-no-reboot",
        *ovmf(tmp_path), "-cdrom", str(chat_iso),
    ]  # fmt: skip
    qemu = subprocess.Popen(cmd)
    out = b""
    try:
        with socket.socket(socket.AF_UNIX) as serial:
            deadline = time.monotonic() + 30
            while serial.connect_ex(str(console)):
                assert time.monotonic() < deadline and qemu.poll() is None
                time.sleep(0.1)
            serial.settimeout(120)
            for turn in range(12):
                while out.count(b"\n> ") <= turn:
                    chunk = serial.recv(4096)
                    assert chunk, out[-2000:]
                    out += chunk
                serial.sendall(b"/help\r")
            while out.count(b"\n> ") <= 12:
                chunk = serial.recv(4096)
                assert chunk, out[-2000:]
                out += chunk
            screendump_and_quit(qemu, monitor, shot)
    finally:
        qemu.kill()
    width, height = map(int, re.search(rb"screen: (\d+)x(\d+)", out).groups())
    scale = max(1, min(width // 1280, height // 720))
    cols, rows = width // (8 * scale), height // (16 * scale)
    text = wrapped(out[out.rindex(b"token0 ") :], cols)
    assert len(text) > rows
    ppm = shot.read_bytes()
    screen = [read_row(ppm, row, scale) for row in range(rows)]
    assert screen[:-1] == [line.rstrip() for line in text[-rows:-1]]
    assert screen[-1].startswith("> ")


def test_iso_script_refuses_bad_arguments(tmp_path):
    script = ROOT / "scripts" / "iso.sh"
    missing = subprocess.run([script], capture_output=True, text=True, check=False)
    assert missing.returncode == 1 and "which model" in missing.stderr
    absent = subprocess.run([script, tmp_path / "x.t0"], capture_output=True, text=True)
    assert absent.returncode == 1 and "missing" in absent.stderr
