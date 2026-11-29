import pytest

from token0 import __version__
from token0.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_:
        main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.strip() == f"token0 {__version__}"


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_:
        main([])
    assert exit_.value.code == 2


def test_tiny_convert_encode_reference(tmp_path, capsys):
    d, out = tmp_path / "tiny", tmp_path / "tiny.t0"
    assert main(["tiny", str(d), "--seed", "3"]) == 0
    assert main(["convert", str(d), "-o", str(out), "--ctx", "64"]) == 0
    assert main(["encode", str(out), "--prompt", "hello", "--raw"]) == 0
    assert main(["encode", str(out), "--prompt", "hello", "--think"]) == 0
    assert main(["reference", str(out), "--tokens", "1,2 3", "-n", "4"]) == 0
    assert main(["reference", str(out), "--prompt", "hi", "-n", "2", "--f32", str(d)]) == 0
    text = capsys.readouterr().out
    assert "wrote" in text and "tokens:" in text and "f32 cosine:" in text


def test_errors_are_reported_without_a_traceback(tmp_path, capsys):
    assert main(["encode", str(tmp_path / "missing.t0"), "--tokens", "1"]) == 1
    assert capsys.readouterr().err.startswith("token0: ")


def test_run_execs_qemu_with_the_model(tmp_path, monkeypatch):
    kernel, model = tmp_path / "k.bin", tmp_path / "m.t0"
    kernel.write_bytes(b"k")
    calls = []
    monkeypatch.setattr("os.execv", lambda path, argv: calls.append(argv))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr("os.access", lambda path, mode: True)
    args = ["run", str(model), "ctx=512", "think", "--kernel", str(kernel), "--smp", "4"]
    assert main(args) == 0
    (argv,) = calls
    assert argv[:3] == ["/usr/bin/qemu-system-x86_64", "-enable-kvm", "-cpu"]
    assert argv[argv.index("-smp") + 1] == "4"
    assert argv[argv.index("-initrd") + 1] == str(model)
    assert argv[-2:] == ["-append", "ctx=512 think"]
    assert "-display" in argv
    monkeypatch.setattr("os.access", lambda path, mode: False)
    assert main([*args, "--vga"]) == 0
    assert "-display" not in calls[1] and "max" in calls[1]


def test_run_needs_qemu_and_a_kernel(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert main(["run", "m.t0", "--kernel", str(tmp_path / "k")]) == 1
    assert "not on PATH" in capsys.readouterr().err
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    assert main(["run", "m.t0", "--kernel", str(tmp_path / "k")]) == 1
    assert "mise run build" in capsys.readouterr().err
