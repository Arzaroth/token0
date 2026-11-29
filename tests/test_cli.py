import pytest

from token0 import __version__
from token0.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_:
        main(["--version"])
    assert exit_.value.code == 0
    assert capsys.readouterr().out.strip() == f"token0 {__version__}"


def test_no_arguments_prints_help(capsys):
    assert main([]) == 0
    assert "usage: token0" in capsys.readouterr().out
