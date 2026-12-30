# Stack

- **Kernel**: NASM 2.16 (`conda:nasm` through mise), one flat binary
  assembled from `kernel/token0.asm`, which includes the other files. No
  linker: `org 0x100000`, code and data in `.text`, zeroed state in `.bss`.
  Built with `-Werror` (minus the section-crossing relocation warnings a flat
  binary with a `.bss` always raises).
- **Host tools**: Python 3.14, uv, numpy. Package `token0` in `tests/oracle/token0`,
  command `token0`.
- **Emulator**: `qemu-system-x86_64` from the system, KVM when available.

## Tasks

| Task | Does |
|---|---|
| `mise run build` | `build/token0.bin`, version taken from `pyproject.toml` |
| `mise run test` | build, then pytest (host tools and QEMU boot tests) |
| `mise run fmt` | ruff format and fixes |
| `mise run coverage` | line coverage of `tests/oracle/token0` (`scripts/coverage.sh`) |
| `mise run iso MODEL.t0` | `build/token0.iso`, a bootable BIOS + UEFI image (`scripts/iso.sh`) |
| `mise run check` | the gate: format, lint, shellcheck, build, tests at the floor |

## CI

`.github/workflows/ci.yml` on GitHub Actions (`ubuntu-latest`): installs the
mise toolchain, QEMU, GRUB for BIOS and UEFI, xorriso, mtools and OVMF,
opens `/dev/kvm` to the runner user, runs `mise run check`.

## Sources

- [mise.toml](../mise.toml), [pyproject.toml](../pyproject.toml), [.github/workflows/ci.yml](../.github/workflows/ci.yml),
  [scripts/coverage.sh](../scripts/coverage.sh)
