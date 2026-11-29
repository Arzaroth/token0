"""The `token0` command."""

import argparse
import sys

from token0 import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="token0", description=__doc__)
    parser.add_argument("--version", action="version", version=f"token0 {__version__}")
    parser.parse_args(argv)
    parser.print_help(sys.stdout)
    return 0
