import re
import subprocess
import time

import pytest
from conftest import KERNEL, boot, qemu_accel
from test_kernel import kernel_tokens, reference_tokens

CPUS = re.compile(rb"cpus: (\d+), threads (\d+)")


@pytest.mark.parametrize("smp", [2, 3, 8])
def test_every_core_gives_the_same_bits(kernel, tiny_model, tiny_model_path, smp):
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    out = boot(f"tokens={','.join(map(str, prompt))} n=6", initrd=tiny_model_path, smp=smp)
    assert CPUS.search(out.stdout).groups() == (str(smp).encode(), str(smp).encode())
    got = [(int(t), int(b, 16)) for t, b in re.findall(rb"gen (\d+) ([0-9a-f]+)", out.stdout)]
    assert got == reference_tokens(tiny_model, prompt, 6)


def test_threads_option_caps_the_workers(kernel, tiny_model_path):
    out = boot("threads=2 tokens=1 n=1", initrd=tiny_model_path, smp=4)
    assert CPUS.search(out.stdout).groups() == (b"4", b"2")
    out = boot("threads=99 tokens=1 n=1", initrd=tiny_model_path, smp=2)
    assert CPUS.search(out.stdout).groups() == (b"2", b"2")


@pytest.mark.parametrize("apic", ["", "x2apic"])
def test_sleeping_cores_wake_for_the_next_turn(kernel, tiny_model, tiny_model_path, apic):
    accel = [*qemu_accel()]
    if apic:
        accel[-1] += ",+x2apic"
    cmd = [
        "qemu-system-x86_64", *accel, "-m", "512M", "-smp", "4",
        "-display", "none", "-serial", "stdio", "-monitor", "none", "-no-reboot",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
        "-kernel", str(KERNEL), "-initrd", str(tiny_model_path), "-append", f"{apic} n=4",
    ]  # fmt: skip
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as qemu:
        assert qemu.stdin is not None
        for line in (b"hi\n", b"again\n", b"/halt\n"):
            time.sleep(0.5)
            qemu.stdin.write(line)
            qemu.stdin.flush()
        out, _ = qemu.communicate(timeout=60)
    assert qemu.returncode == 1
    assert out.count(b"[4 tokens") == 2


def test_single_thread_model_still_matches(kernel, tiny_model, tiny_model_path):
    assert kernel_tokens(tiny_model_path, [3, 2, 1], 4) == reference_tokens(
        tiny_model, [3, 2, 1], 4
    )


def test_x2apic_mode_gives_the_same_bits(kernel, tiny_model, tiny_model_path):
    out = boot("x2apic tokens=5,6,7 n=4", initrd=tiny_model_path, smp=4, cpu_extra="+x2apic")
    assert b"cpus: 4, threads 4, " in out.stdout and b", x2APIC" in out.stdout
    got = [(int(t), int(b, 16)) for t, b in re.findall(rb"gen (\d+) ([0-9a-f]+)", out.stdout)]
    assert got == reference_tokens(tiny_model, [5, 6, 7], 4)


def test_one_core_per_socket_is_counted(kernel, tiny_model_path):
    out = boot("tokens=1 n=1", initrd=tiny_model_path, smp="4,sockets=4,cores=1,threads=1")
    assert CPUS.search(out.stdout).groups() == (b"4", b"4")


def test_cores_on_every_socket_are_counted(kernel, tiny_model_path):
    out = boot("tokens=1 n=1", initrd=tiny_model_path, smp="4,sockets=2,cores=2,threads=1")
    assert CPUS.search(out.stdout).groups() == (b"4", b"4")


def test_hotplug_slots_are_not_waited_for(kernel, tiny_model_path):
    out = boot("tokens=1 n=1", initrd=tiny_model_path, smp="2,maxcpus=8")
    assert CPUS.search(out.stdout).groups() == (b"2", b"2")


def test_without_acpi_cpuid_still_finds_every_core(kernel, tiny_model_path):
    out = boot("tokens=1 n=1", initrd=tiny_model_path, smp=4, machine="acpi=off")
    assert CPUS.search(out.stdout).groups() == (b"4", b"4")
