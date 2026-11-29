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
