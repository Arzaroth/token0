from conftest import boot

from token0 import __version__


def test_boots_to_long_mode_and_prints_the_version(kernel):
    out = boot("exit")
    assert out.returncode == 1, out.stderr
    assert f"token0 {__version__}".encode() in out.stdout
    assert b"cmdline: " in out.stdout
